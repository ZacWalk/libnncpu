cmake_minimum_required(VERSION 3.21)

# libnncpu: AI on the CPU, as two static libraries behind plain-C APIs. llmcpu runs large language models from GGUF
# files on x86-64 with AVX2 and FMA, through kernels it JIT-compiles; mlp is a multilayer perceptron in scalar
# binary32 that gives the same bits everywhere. A project that adds libnncpu gets the libraries alone - llmcpu::llmcpu
# and mlp::mlp - and turns either off with LIBNNCPU_LLM or LIBNNCPU_MLP; the llmcpu app, the examples and the tests
# are built only when libnncpu is the top-level project. The CRT is the consumer's choice.
project(libnncpu LANGUAGES C CXX)

set(LLMCPU_VERSION 0.3.0)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(LIBNNCPU_LLM "Build llmcpu, the language-model runtime (x86-64 with AVX2 and FMA)" ON)
option(LIBNNCPU_MLP "Build mlp, the multilayer perceptron" ON)
option(LLMCPU_BUILD_APP "Build llmcpu, the command-line app, which also runs llmcpu's tests" ${PROJECT_IS_TOP_LEVEL})
option(LLMCPU_BUILD_EXAMPLES "Build llmcpu's C examples" OFF)
option(MLP_BUILD_EXAMPLE "Build the Fashion-MNIST example on mlp" OFF)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# Release and RelWithDebInfo are compiled for speed with full inlining. CMake's MSVC RelWithDebInfo downgrades
# /O2's implied /Ob2 to /Ob1, which limits inlining to functions marked inline; replace /Ob1 with /Ob2 rather than
# appending (which triggers D9025) for C and C++ before any library is added.
if(MSVC)
    foreach(_libnncpu_lang IN ITEMS C CXX)
        if(DEFINED CMAKE_${_libnncpu_lang}_FLAGS_RELWITHDEBINFO)
            string(REGEX REPLACE "(^| )/Ob1( |$)" "\\1/Ob2\\2"
                CMAKE_${_libnncpu_lang}_FLAGS_RELWITHDEBINFO "${CMAKE_${_libnncpu_lang}_FLAGS_RELWITHDEBINFO}")
        endif()
    endforeach()
endif()

# GCC's Release is CMake's -O3. Its Debug build checks what MSVC's Debug library checks - an index past the end -
# with libstdc++'s assertions.
if(NOT MSVC)
    add_compile_definitions($<$<CONFIG:Debug>:_GLIBCXX_ASSERTIONS>)
endif()

# No dependencies yet: cmake/dd-dependencies.json is empty. A sibling checkout a declaration names would be built in
# place of its pin.
if(PROJECT_IS_TOP_LEVEL)
    option(DD_SIBLINGS "Build a dependency from the sibling checkout its declaration names, where one exists" ON)
    include(FetchContent)
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/dependencies.cmake")
    dd_load_dependencies("${CMAKE_CURRENT_SOURCE_DIR}/cmake/dd-dependencies.json")
endif()

# Every target here builds without a warning: /W4 with MSVC, -Wall -Wextra with GCC.
function(libnncpu_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8 $<$<COMPILE_LANGUAGE:CXX>:/EHsc>)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra)
    endif()
endfunction()

# ---- llmcpu -------------------------------------------------------------------------------------------------------

if(LIBNNCPU_LLM)
    if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64)$")
        message(FATAL_ERROR "llmcpu emits x86-64 code and needs an x86-64 build; -DLIBNNCPU_LLM=OFF builds mlp alone.")
    endif()
    find_package(Threads REQUIRED)

    # No /fp:fast or -ffast-math: the hot loops are emitted by the JIT or written with intrinsics and llmcpu's own
    # exp, and fast-math would license the compiler to reorder the reductions whose order keeps a batch row's bits
    # equal to decoding's (docs/design.md). Measured against /fp:fast on the library (Gemma 3 1B Q6_K, interleaved
    # runs): decoding no slower, prompt processing about 2% slower; greedy text can differ between the two builds.
    if(MSVC)
        set(LLMCPU_DEFINITIONS _CRT_SECURE_NO_WARNINGS UNICODE _UNICODE)
        # No /GL (whole-program optimisation): its objects link only with the exact toolset that built them, which
        # would make an installed llmcpu.lib unusable elsewhere, and cross-file inlining could carry AVX2 code into
        # baseline.cpp's CPU check. Program databases in every configuration, for the crash handlers' reports.
        set(LLMCPU_OPTIONS /Zc:__cplusplus /Zi)
        set(LLMCPU_LINK_OPTIONS /DEBUG $<$<NOT:$<CONFIG:Debug>>:/OPT:REF$<SEMICOLON>/OPT:ICF>)
        set(LLMCPU_SIMD_FLAGS /arch:AVX2)
    else()
        set(LLMCPU_DEFINITIONS)
        set(LLMCPU_OPTIONS)
        set(LLMCPU_LINK_OPTIONS)
        set(LLMCPU_SIMD_FLAGS -mavx2 -mfma -mf16c)
    endif()

    # Source lists are explicit, not globbed: a new .cpp does nothing until it is listed here.
    #
    # Code that must run on any x86-64 CPU: the check that decides whether llmcpu can run at all, and every public
    # function a caller can reach before it has passed (see baseline.cpp). Built without AVX flags.
    set(LIBLLMCPU_PORTABLE_SOURCES
        src/libllmcpu/baseline.cpp
        src/libllmcpu/sys_linux.cpp
        src/libllmcpu/sys_win.cpp
    )
    # Everything else: kernels, model and runtime, built for AVX2 and FMA.
    set(LIBLLMCPU_SIMD_SOURCES
        src/libllmcpu/emitter_avx2.cpp
        src/libllmcpu/emitter_x64.cpp
        src/libllmcpu/gguf.cpp
        src/libllmcpu/jit_buffer.cpp
        src/libllmcpu/jit_kernel.cpp
        src/libllmcpu/jit_ops.cpp
        src/libllmcpu/llmcpu.cpp
        src/libllmcpu/model.cpp
        src/libllmcpu/nn_ops.cpp
        src/libllmcpu/runtime.cpp
        src/libllmcpu/session.cpp
        src/libllmcpu/tokenizer.cpp
    )
    set_source_files_properties(${LIBLLMCPU_SIMD_SOURCES} PROPERTIES COMPILE_OPTIONS "${LLMCPU_SIMD_FLAGS}")

    # llmcpu.lib on Windows and libllmcpu.a elsewhere. Its public API is the one header src/libllmcpu/llmcpu.h.
    add_library(libllmcpu STATIC ${LIBLLMCPU_PORTABLE_SOURCES} ${LIBLLMCPU_SIMD_SOURCES})
    add_library(llmcpu::llmcpu ALIAS libllmcpu)
    set_target_properties(libllmcpu PROPERTIES OUTPUT_NAME llmcpu EXPORT_NAME llmcpu)
    target_include_directories(libllmcpu PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/libllmcpu>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_compile_features(libllmcpu PRIVATE cxx_std_23)
    target_link_libraries(libllmcpu PUBLIC Threads::Threads)
    if(WIN32)
        target_link_libraries(libllmcpu PRIVATE winhttp shell32)
    endif()
    target_compile_definitions(libllmcpu PRIVATE ${LLMCPU_DEFINITIONS} LLMCPU_VERSION="${LLMCPU_VERSION}")
    libnncpu_warnings(libllmcpu)
    target_compile_options(libllmcpu PRIVATE ${LLMCPU_OPTIONS})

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
        VERSION "${LLMCPU_VERSION}"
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

    # llmcpu, the command-line app: chat, model picker and downloader, inspection tools and the self-tests (--test).
    # One binary in exe/ on every platform, llmcpu-d in Debug, so both live side by side.
    if(PROJECT_IS_TOP_LEVEL AND LLMCPU_BUILD_APP)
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
        target_compile_features(llmcpu PRIVATE cxx_std_23)
        target_compile_definitions(llmcpu PRIVATE ${LLMCPU_DEFINITIONS} $<$<BOOL:${MSVC}>:_CONSOLE>)
        libnncpu_warnings(llmcpu)
        target_compile_options(llmcpu PRIVATE ${LLMCPU_OPTIONS})
        target_link_options(llmcpu PRIVATE ${LLMCPU_LINK_OPTIONS})
        set_target_properties(llmcpu PROPERTIES
            OUTPUT_NAME llmcpu
            OUTPUT_NAME_DEBUG llmcpu-d
            RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/exe"
            RUNTIME_OUTPUT_DIRECTORY_DEBUG "${PROJECT_SOURCE_DIR}/exe"
            RUNTIME_OUTPUT_DIRECTORY_RELEASE "${PROJECT_SOURCE_DIR}/exe"
            RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${PROJECT_SOURCE_DIR}/exe"
            RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${PROJECT_SOURCE_DIR}/exe"
        )
    endif()

    # Plain C against llmcpu.h, so the header stays valid C; linked by the C++ driver because libllmcpu is C++.
    if(PROJECT_IS_TOP_LEVEL AND LLMCPU_BUILD_EXAMPLES)
        foreach(example minimal embed function_call)
            string(REPLACE "_" "-" target "llmcpu-${example}")
            add_executable(${target} examples/${example}.c)
            target_link_libraries(${target} PRIVATE libllmcpu)
            target_compile_definitions(${target} PRIVATE ${LLMCPU_DEFINITIONS})
            libnncpu_warnings(${target})
            target_link_options(${target} PRIVATE ${LLMCPU_LINK_OPTIONS})
            set_target_properties(${target} PROPERTIES LINKER_LANGUAGE CXX)
        endforeach()
    endif()
endif()

# ---- mlp ----------------------------------------------------------------------------------------------------------

if(LIBNNCPU_MLP)
    # Its public API is the one header src/libmlp/mlp.h; mlp_model.h is internal.
    add_library(mlp STATIC
        src/libmlp/checkpoint.cpp
        src/libmlp/mlp.cpp
        src/libmlp/mlp.h
        src/libmlp/mlp_model.h
        src/libmlp/network.cpp
        src/libmlp/system.cpp
    )
    add_library(mlp::mlp ALIAS mlp)
    target_include_directories(mlp PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/libmlp>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_compile_features(mlp PRIVATE cxx_std_23)
    libnncpu_warnings(mlp)
    # The numerics are scalar binary32 in a fixed order, the same on every compiler, which no fused multiply-add
    # and no fast-math reassociation may change, whatever flags a consumer builds the rest with.
    if(MSVC)
        target_compile_options(mlp PRIVATE /fp:precise)
    else()
        target_compile_options(mlp PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    # Seed 0's entropy: BCryptGenRandom on Windows, getrandom elsewhere.
    if(WIN32)
        target_link_libraries(mlp PRIVATE bcrypt)
    endif()

    install(TARGETS mlp EXPORT mlpTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    install(FILES src/libmlp/mlp.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    configure_package_config_file(
        cmake/mlpConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/mlpConfig.cmake"
        INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/mlp"
    )
    install(EXPORT mlpTargets FILE mlpTargets.cmake NAMESPACE mlp::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/mlp"
    )
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/mlpConfig.cmake" DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/mlp")

    # The Fashion-MNIST classifier on mlp's C API; tools/fetch_fashion_mnist.py fetches the data it reads.
    if(PROJECT_IS_TOP_LEVEL AND MLP_BUILD_EXAMPLE)
        add_executable(fashion_mnist
            examples/fashion_mnist/dataset.cpp
            examples/fashion_mnist/dataset.h
            examples/fashion_mnist/main.cpp
        )
        target_link_libraries(fashion_mnist PRIVATE mlp::mlp)
        target_compile_features(fashion_mnist PRIVATE cxx_std_23)
        libnncpu_warnings(fashion_mnist)
    endif()
endif()

# ---- tests --------------------------------------------------------------------------------------------------------

# Only when built directly; a consumer that fetches libnncpu does not want its tests. None needs a model, the real
# dataset or the network, and none writes outside the build tree.
if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
endif()
if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
    # llmcpu's tests, in src/appllmcpu/tests.cpp, write their tiny GGUF files to the temporary directory, which is
    # this one of the build's own.
    if(TARGET llmcpu)
        set(llmcpu_test_temp "${CMAKE_CURRENT_BINARY_DIR}/test-temp/llmcpu")
        file(MAKE_DIRECTORY "${llmcpu_test_temp}")
        add_test(NAME llmcpu-selftest COMMAND llmcpu --test)
        set_tests_properties(llmcpu-selftest PROPERTIES
            TIMEOUT 300 LABELS "llmcpu;headless"
            PASS_REGULAR_EXPRESSION "llmcpu: [0-9]+ passed, 0 failed"
            ENVIRONMENT "TMP=${llmcpu_test_temp};TEMP=${llmcpu_test_temp};TMPDIR=${llmcpu_test_temp}")
    endif()

    if(TARGET mlp)
        add_executable(mlp_tests tests/mlp_tests.cpp)
        target_link_libraries(mlp_tests PRIVATE mlp::mlp)
        target_compile_features(mlp_tests PRIVATE cxx_std_23)
        libnncpu_warnings(mlp_tests)
        add_test(NAME mlp COMMAND mlp_tests "${CMAKE_CURRENT_BINARY_DIR}/test-temp/mlp")
        set_tests_properties(mlp PROPERTIES TIMEOUT 120 LABELS "mlp;headless")
    endif()

    # The example's own checks, on a small dataset shaped like Fashion-MNIST that CMake generates.
    if(TARGET fashion_mnist)
        set(fashion_mnist_data "${CMAKE_CURRENT_BINARY_DIR}/test-temp/fashion_mnist")
        add_test(NAME fashion_mnist.dataset
            COMMAND "${CMAKE_COMMAND}" "-DOUT_DIR=${fashion_mnist_data}"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/fashion_mnist_data.cmake")
        set_tests_properties(fashion_mnist.dataset PROPERTIES
            FIXTURES_SETUP fashion_mnist_data TIMEOUT 120 LABELS "mlp;headless")
        foreach(case runs loads accuracy reproducible rejects-invalid-topology)
            add_test(NAME fashion_mnist.${case}
                COMMAND "${CMAKE_COMMAND}"
                        "-DEXAMPLE=$<TARGET_FILE:fashion_mnist>"
                        "-DCASE=${case}"
                        "-DTRAIN_CSV=${fashion_mnist_data}/train.csv"
                        "-DTEST_CSV=${fashion_mnist_data}/test.csv"
                        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/fashion_mnist_smoke.cmake")
            set_tests_properties(fashion_mnist.${case} PROPERTIES
                FIXTURES_REQUIRED fashion_mnist_data TIMEOUT 120 LABELS "mlp;headless")
        endforeach()
    endif()
endif()
