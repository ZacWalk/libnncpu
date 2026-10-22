# llmcpu — run LLMs on the CPU
#
# Targets:
#   libllmcpu    static library (llmcpu.lib / libllmcpu.a): GGUF loading, the JIT,
#                the kernels, the forward pass, the tokenizer and sessions.
#                Its public API is the one header src/libllmcpu/llmcpu.h.
#   llmcpu       the command-line app (src/appllmcpu): chat REPL, model picker
#                and downloader, inspection tools, and the self-tests (--test).
#   llmcpu-minimal, llmcpu-embed, llmcpu-function-call
#                optional plain-C consumers of llmcpu.h (examples/): one chat
#                message, semantic search, and a FunctionGemma call.
#
#   cmake --preset release && cmake --build --preset release   -> exe/llmcpu[.exe]
#   cmake --preset debug   && cmake --build --preset debug     -> exe/llmcpu-d[.exe]
#
# Using libllmcpu from another CMake project:
#   add_subdirectory(path/to/libllmcpu)    # the app and examples are skipped there
#   target_link_libraries(myapp PRIVATE llmcpu::llmcpu)
#
# Requires: CMake 3.21+, Ninja, and MSVC v143+ / g++ 10+ / clang++ 12+.
# Target CPU baseline is x86-64 with AVX2 + FMA.

cmake_minimum_required(VERSION 3.21)

project(llmcpu VERSION 0.3.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(LLMCPU_BUILD_APP "Build the llmcpu command-line app" ${PROJECT_IS_TOP_LEVEL})
option(LLMCPU_BUILD_EXAMPLES "Build the examples" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
	set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

# ---- compiler settings shared by every target ------------------------------

if(MSVC)
	set(LLMCPU_COMMON_DEFINITIONS _CRT_SECURE_NO_WARNINGS UNICODE _UNICODE $<$<CONFIG:Debug>:_DEBUG>)
	# No /GL (whole-program optimisation): its objects link only with the exact
	# toolset that built them, which would make an installed llmcpu.lib unusable
	# elsewhere, and cross-file inlining could carry AVX2 code into
	# baseline.cpp's CPU gate.
	set(LLMCPU_COMMON_OPTIONS
		/W3
		/permissive-
		/Zc:__cplusplus
		/utf-8 # sources contain UTF-8 literals (U+2581, µ)
		/Zi
		$<$<NOT:$<CONFIG:Debug>>:/O2;/Oi;/Ot;/Gy>
	)
	set(LLMCPU_LINK_OPTIONS /DEBUG $<$<NOT:$<CONFIG:Debug>>:/OPT:REF;/OPT:ICF>)
	set(LLMCPU_SIMD_FLAGS /arch:AVX2)
	set(LLMCPU_FAST_MATH /fp:fast)
else()
	set(LLMCPU_COMMON_DEFINITIONS $<$<CONFIG:Debug>:_DEBUG>)
	set(LLMCPU_COMMON_OPTIONS
		-Wall -Wextra
		-Wno-unused-parameter
		-Wno-missing-field-initializers
		$<$<CONFIG:Debug>:-O0;-g>
		$<$<NOT:$<CONFIG:Debug>>:-O3>
	)
	set(LLMCPU_LINK_OPTIONS)
	set(LLMCPU_SIMD_FLAGS -mavx2 -mfma -mf16c)
	set(LLMCPU_FAST_MATH $<$<NOT:$<CONFIG:Debug>>:-ffast-math;-fno-finite-math-only>)
endif()

# ---- libllmcpu --------------------------------------------------------------
#
# Source lists are explicit, not globbed: a new .cpp does nothing until it is
# listed here.

# Code that must run on any x86-64 CPU: the check that decides whether llmcpu
# can run at all, and every public function a caller can reach before it has
# passed (see baseline.cpp). Built without AVX flags.
set(LIBLLMCPU_PORTABLE_SOURCES
	src/libllmcpu/baseline.cpp
	src/libllmcpu/sys_linux.cpp
	src/libllmcpu/sys_win.cpp
)

# Everything else: kernels, model and runtime, built for AVX2 + FMA.
set(LIBLLMCPU_SIMD_SOURCES
	src/libllmcpu/emitter_avx2.cpp
	src/libllmcpu/emitter_x64.cpp
	src/libllmcpu/gguf.cpp
	src/libllmcpu/jit_buffer.cpp
	src/libllmcpu/jit_kernel.cpp
	src/libllmcpu/jit_ops.cpp
	src/libllmcpu/model.cpp
	src/libllmcpu/nn_ops.cpp
	src/libllmcpu/llmcpu.cpp
	src/libllmcpu/runtime.cpp
	src/libllmcpu/session.cpp
	src/libllmcpu/tokenizer.cpp
)
set_source_files_properties(${LIBLLMCPU_SIMD_SOURCES} PROPERTIES COMPILE_OPTIONS "${LLMCPU_SIMD_FLAGS}")

add_library(libllmcpu STATIC ${LIBLLMCPU_PORTABLE_SOURCES} ${LIBLLMCPU_SIMD_SOURCES})
add_library(llmcpu::llmcpu ALIAS libllmcpu)
set_target_properties(libllmcpu PROPERTIES OUTPUT_NAME llmcpu EXPORT_NAME llmcpu) # llmcpu.lib / libllmcpu.a
target_include_directories(libllmcpu PUBLIC
	$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/libllmcpu>
	$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(libllmcpu PUBLIC Threads::Threads)
if(WIN32)
	target_link_libraries(libllmcpu PRIVATE winhttp shell32)
endif()
target_compile_definitions(libllmcpu PRIVATE ${LLMCPU_COMMON_DEFINITIONS} LLMCPU_VERSION="${PROJECT_VERSION}")
target_compile_options(libllmcpu PRIVATE ${LLMCPU_COMMON_OPTIONS} ${LLMCPU_FAST_MATH})

install(TARGETS libllmcpu EXPORT llmcpuTargets
	ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
	INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(FILES src/libllmcpu/llmcpu.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

configure_package_config_file(
	cmake/llmcpuConfig.cmake.in
	"${CMAKE_CURRENT_BINARY_DIR}/llmcpuConfig.cmake"
	INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/llmcpu"
)
write_basic_package_version_file(
	"${CMAKE_CURRENT_BINARY_DIR}/llmcpuConfigVersion.cmake"
	VERSION "${PROJECT_VERSION}"
	COMPATIBILITY SameMajorVersion
)
install(EXPORT llmcpuTargets FILE llmcpuTargets.cmake NAMESPACE llmcpu::
	DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/llmcpu"
)
install(FILES
	"${CMAKE_CURRENT_BINARY_DIR}/llmcpuConfig.cmake"
	"${CMAKE_CURRENT_BINARY_DIR}/llmcpuConfigVersion.cmake"
	DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/llmcpu"
)

# ---- the llmcpu app ---------------------------------------------------------

if(LLMCPU_BUILD_APP)
	add_executable(llmcpu
		src/appllmcpu/chat.cpp
		src/appllmcpu/cli.cpp
		src/appllmcpu/devtools.cpp
		src/appllmcpu/embed.cpp
		src/appllmcpu/main.cpp
		src/appllmcpu/models.cpp
		src/appllmcpu/platform.cpp
		src/appllmcpu/tests.cpp
		src/appllmcpu/ui.cpp
	)
	target_link_libraries(llmcpu PRIVATE libllmcpu)
	target_compile_definitions(llmcpu PRIVATE ${LLMCPU_COMMON_DEFINITIONS} $<$<BOOL:${MSVC}>:_CONSOLE>)
	target_compile_options(llmcpu PRIVATE ${LLMCPU_COMMON_OPTIONS})
	target_link_options(llmcpu PRIVATE ${LLMCPU_LINK_OPTIONS})
	# Debug builds are llmcpu-d so both binaries can live in exe/ side by side.
	set_target_properties(llmcpu PROPERTIES
		OUTPUT_NAME llmcpu
		OUTPUT_NAME_DEBUG llmcpu-d
		RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/exe"
	)
	foreach(cfg Debug Release RelWithDebInfo MinSizeRel)
		string(TOUPPER "${cfg}" cfg_upper)
		set_target_properties(llmcpu PROPERTIES
			RUNTIME_OUTPUT_DIRECTORY_${cfg_upper} "${CMAKE_SOURCE_DIR}/exe")
	endforeach()

	enable_testing()
	add_test(NAME llmcpu-selftest COMMAND llmcpu --test)
	set_tests_properties(llmcpu-selftest PROPERTIES LABELS llmcpu)
endif()

# ---- examples ---------------------------------------------------------------

if(LLMCPU_BUILD_EXAMPLES)
	# Plain C against llmcpu.h; linked with the C++ driver because libllmcpu is C++.
	foreach(example minimal embed function_call)
		string(REPLACE "_" "-" target "llmcpu-${example}")
		add_executable(${target} examples/${example}.c)
		target_link_libraries(${target} PRIVATE libllmcpu)
		target_compile_options(${target} PRIVATE $<IF:$<BOOL:${MSVC}>,/W3,-Wall>)
		target_link_options(${target} PRIVATE ${LLMCPU_LINK_OPTIONS})
		set_target_properties(${target} PROPERTIES LINKER_LANGUAGE CXX)
	endforeach()
endif()
