cmake_minimum_required(VERSION 3.21)

# libnncpu: AI on the CPU, as two static C libraries on dd.h. llmcpu runs large language models from GGUF files on
# x86-64 with AVX2, FMA and F16C, through kernels it JIT-compiles; mlp is a multilayer perceptron in scalar binary32
# that gives the same bits for ReLU and linear networks across supported builds. A project that adds libnncpu gets the
# libraries alone - llmcpu::llmcpu and mlp::mlp - and turns either off with LIBNNCPU_LLM or LIBNNCPU_MLP. The tests,
# the examples and the llmcpu app are built only when libnncpu is the top-level project - the app unless LIBNNCPU_APPS
# is off. The CRT is the consumer's choice.
project(libnncpu LANGUAGES C)

set(LLMCPU_VERSION 0.4.0)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(LIBNNCPU_LLM "Build llmcpu, the language-model runtime (x86-64 with AVX2, FMA and F16C)" ON)
option(LIBNNCPU_MLP "Build mlp, the multilayer perceptron" ON)
# The llmcpu app is C17 on llmcpu.h and libdesktop's sys and web; it is built, with its tests, when libnncpu is the
# top-level project, and LIBNNCPU_APPS=OFF leaves it, and libdesktop with it, out.
option(LIBNNCPU_APPS "Build the llmcpu command-line app" ON)
option(LLMCPU_BUILD_EXAMPLES "Build llmcpu's C examples" OFF)
option(MLP_BUILD_EXAMPLE "Build the Fashion-MNIST example on mlp" OFF)

# Only the C++ header checks need a C++ compiler here. The app's dependency
# enables its own languages.
if(PROJECT_IS_TOP_LEVEL OR DD_WORKSPACE_BUILD)
    include(CTest)
    if(BUILD_TESTING AND (LIBNNCPU_LLM OR LIBNNCPU_MLP))
        enable_language(CXX)
    endif()
endif()

option(LIBNNCPU_SANITIZE "Instrument libnncpu and its tests with ASan (and fatal UBSan with GCC)" OFF)
if(LIBNNCPU_SANITIZE)
    if(MSVC)
        foreach(_libnncpu_lang IN ITEMS C CXX)
            string(REGEX REPLACE "/RTC[1csu]+" "" CMAKE_${_libnncpu_lang}_FLAGS_DEBUG "${CMAKE_${_libnncpu_lang}_FLAGS_DEBUG}")
        endforeach()
        set(CMAKE_MSVC_RUNTIME_CHECKS "")
        add_compile_options(/fsanitize=address)
        add_link_options(/INCREMENTAL:NO)
    elseif(CMAKE_C_COMPILER_ID STREQUAL "GNU")
        add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address,undefined)
    else()
        add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address)
    endif()
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
# dd's C settings: dd_c_target() on every first-party C target.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/dd-c.cmake")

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

# The app's one dependency, libdesktop - its sys and web - is declared in cmake/dd-dependencies.json. A sibling checkout
# the declaration names (../libdesktop) is built in place of its pin, which stays recorded for a clone without the
# sibling.
if((PROJECT_IS_TOP_LEVEL OR DD_WORKSPACE_BUILD) AND LIBNNCPU_LLM AND LIBNNCPU_APPS)
    option(DD_SIBLINGS "Build a dependency from the sibling checkout its declaration names, where one exists" ON)
    include(FetchContent)
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/dependencies.cmake")
    dd_load_dependencies("${CMAKE_CURRENT_SOURCE_DIR}/cmake/dd-dependencies.json")
    if(NOT TARGET libdesktop::sys OR NOT TARGET libdesktop::web)
        message(FATAL_ERROR "The llmcpu app needs libdesktop's C sys and web targets. "
            "Use a compatible sibling libdesktop checkout or configure with -DLIBNNCPU_APPS=OFF.")
    endif()
endif()

# The one C++ target - the public headers' C++ check - builds without a warning at /W4 or -Wall -Wextra.
function(libnncpu_cxx_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/utf-8;/EHsc>")
    else()
        target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>")
    endif()
endfunction()

# The examples' host: the application's allocator, mapped files, printing, the clock and executable memory. The
# fenced file for the platform holds the system calls.
function(libnncpu_example_host)
    if(TARGET libnncpu_example_host)
        return()
    endif()
    if(WIN32)
        set(platform_source examples/example_host_win.c)
    else()
        set(platform_source examples/example_host_posix.c)
    endif()
    add_library(libnncpu_example_host STATIC
        examples/example_alloc.c
        examples/example_host.c
        examples/example_host.h
        ${platform_source}
    )
    target_include_directories(libnncpu_example_host PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/examples" "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(WIN32)
        set_source_files_properties(${platform_source} PROPERTIES COMPILE_DEFINITIONS WIN32_LEAN_AND_MEAN)
    else()
        set_source_files_properties(${platform_source} PROPERTIES COMPILE_DEFINITIONS _DEFAULT_SOURCE)
    endif()
    dd_c_target(libnncpu_example_host)
endfunction()

# ---- llmcpu -------------------------------------------------------------------------------------------------------

if(LIBNNCPU_LLM)
    if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64)$")
        message(FATAL_ERROR "llmcpu emits x86-64 code and needs an x86-64 build; -DLIBNNCPU_LLM=OFF builds mlp alone.")
    endif()

    # No /fp:fast or -ffast-math: the hot loops are emitted by the JIT or written with intrinsics and llmcpu's own
    # exp, and fast-math would license the compiler to reorder the reductions whose order keeps a batch row's bits
    # equal to decoding's (docs/design.md). Measured against /fp:fast on the library (Gemma 3 1B Q6_K, interleaved
    # runs): decoding no slower, prompt processing about 2% slower; greedy text can differ between the two builds.
    if(MSVC)
        # No /GL (whole-program optimisation): its objects link only with the exact toolset that built them, which
        # would make an installed llmcpu.lib unusable elsewhere, and cross-file inlining could carry AVX2 code into
        # baseline.c's CPU check. Program databases in every configuration, for the crash handlers' reports.
        set(LLMCPU_OPTIONS /Zi)
        set(LLMCPU_LINK_OPTIONS /DEBUG $<$<NOT:$<CONFIG:Debug>>:/OPT:REF$<SEMICOLON>/OPT:ICF>)
        set(LLMCPU_SIMD_FLAGS /arch:AVX2)
    else()
        set(LLMCPU_OPTIONS)
        set(LLMCPU_LINK_OPTIONS)
        set(LLMCPU_SIMD_FLAGS -mavx2 -mfma -mf16c)
    endif()

    # Source lists are explicit, not globbed: a new .c does nothing until it is listed here.
    #
    # Code that must run on any x86-64 CPU: the check that decides whether llmcpu can run at all, and every public
    # function a caller can reach before it has passed (see baseline.c), with the fenced CPU and atomic primitives of
    # the compiler. Built without AVX flags.
    set(LIBLLMCPU_PORTABLE_SOURCES
        src/libllmcpu/llmcpu_base.c
        src/libllmcpu/baseline.c
    )
    if(MSVC)
        list(APPEND LIBLLMCPU_PORTABLE_SOURCES src/libllmcpu/cpuid_win.c src/libllmcpu/atomic_win.c)
    else()
        list(APPEND LIBLLMCPU_PORTABLE_SOURCES src/libllmcpu/cpuid_posix.c src/libllmcpu/atomic_posix.c)
    endif()
    # Everything else: kernels, model and runtime, built for AVX2, FMA and F16C. The JIT's calling convention is the
    # platform's: emitter_x64_win.c or emitter_x64_posix.c.
    set(LIBLLMCPU_SIMD_SOURCES
        src/libllmcpu/emitter_avx2.c
        src/libllmcpu/emitter_x64.c
        src/libllmcpu/gguf.c
        src/libllmcpu/jit_buffer.c
        src/libllmcpu/jit_kernel.c
        src/libllmcpu/jit_ops.c
        src/libllmcpu/llmcpu.c
        src/libllmcpu/model.c
        src/libllmcpu/model_forward.c
        src/libllmcpu/nn_ops.c
        src/libllmcpu/nn_ops_attn.c
        src/libllmcpu/nn_ops_avx2.c
        src/libllmcpu/runtime.c
        src/libllmcpu/session.c
        src/libllmcpu/tokenizer.c
    )
    if(WIN32)
        list(APPEND LIBLLMCPU_SIMD_SOURCES src/libllmcpu/emitter_x64_win.c)
    else()
        list(APPEND LIBLLMCPU_SIMD_SOURCES src/libllmcpu/emitter_x64_posix.c)
    endif()
    set_source_files_properties(${LIBLLMCPU_SIMD_SOURCES} PROPERTIES COMPILE_OPTIONS "${LLMCPU_SIMD_FLAGS}")

    # llmcpu.lib on Windows and libllmcpu.a elsewhere. Its public API is src/libllmcpu/llmcpu.h, over include/dd.h.
    add_library(libllmcpu STATIC ${LIBLLMCPU_PORTABLE_SOURCES} ${LIBLLMCPU_SIMD_SOURCES})
    add_library(llmcpu::llmcpu ALIAS libllmcpu)
    set_target_properties(libllmcpu PROPERTIES OUTPUT_NAME llmcpu EXPORT_NAME llmcpu)
    target_include_directories(libllmcpu PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/libllmcpu>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    dd_c_target(libllmcpu)
    # libm on Linux: the kernels and the model call expf, sqrtf and the like. PRIVATE still reaches the consumers of a
    # static library, so a C consumer links it too.
    if(NOT MSVC)
        target_link_libraries(libllmcpu PRIVATE m)
    endif()
    target_compile_options(libllmcpu PRIVATE ${LLMCPU_OPTIONS})

    install(TARGETS libllmcpu EXPORT llmcpuTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    install(FILES src/libllmcpu/llmcpu.h include/dd.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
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

    # llmcpu, the command-line app: chat, model picker and downloader, and inspection tools, in C17 on llmcpu.h - and
    # for the inspection tools libllmcpu's internal headers - and on libdesktop's sys, for files, mappings, the
    # console, threads, executable memory and the clock, and web, for downloads (declared in cmake/dd-dependencies.json
    # and built beside the project). Its sources but main.c are the static library llmcpu_app, which its tests link
    # too; native_win.c or native_posix.c holds the little sys does not. One binary in exe/ on every platform, llmcpu-d
    # in Debug, so both live side by side.
    if((PROJECT_IS_TOP_LEVEL OR DD_WORKSPACE_BUILD) AND LIBNNCPU_APPS)
        if(WIN32)
            set(LLMCPU_APP_NATIVE_SOURCE src/appllmcpu/native_win.c)
            set_source_files_properties(${LLMCPU_APP_NATIVE_SOURCE} PROPERTIES COMPILE_DEFINITIONS WIN32_LEAN_AND_MEAN)
        else()
            set(LLMCPU_APP_NATIVE_SOURCE src/appllmcpu/native_posix.c)
        endif()
        add_library(llmcpu_app STATIC
            src/appllmcpu/app.c
            src/appllmcpu/app.h
            src/appllmcpu/chat.c
            src/appllmcpu/chat.h
            src/appllmcpu/cli.c
            src/appllmcpu/cli.h
            src/appllmcpu/devtools.c
            src/appllmcpu/devtools.h
            src/appllmcpu/download.c
            src/appllmcpu/download.h
            src/appllmcpu/embed.c
            src/appllmcpu/embed.h
            src/appllmcpu/host.c
            src/appllmcpu/host.h
            src/appllmcpu/model_catalog.c
            src/appllmcpu/models.c
            src/appllmcpu/models.h
            src/appllmcpu/native.h
            src/appllmcpu/platform.c
            src/appllmcpu/platform.h
            src/appllmcpu/ui.c
            src/appllmcpu/ui.h
            ${LLMCPU_APP_NATIVE_SOURCE}
        )
        target_include_directories(llmcpu_app PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src/appllmcpu")
        target_link_libraries(llmcpu_app PUBLIC libllmcpu libdesktop::sys libdesktop::web)
        if(NOT MSVC)
            target_link_libraries(llmcpu_app PUBLIC m)
        endif()
        dd_c_target(llmcpu_app)
        target_compile_options(llmcpu_app PRIVATE ${LLMCPU_OPTIONS})

        add_executable(llmcpu src/appllmcpu/main.c)
        target_link_libraries(llmcpu PRIVATE llmcpu_app)
        dd_c_target(llmcpu)
        target_compile_options(llmcpu PRIVATE ${LLMCPU_OPTIONS})
        target_link_options(llmcpu PRIVATE ${LLMCPU_LINK_OPTIONS})
        if(LIBNNCPU_SANITIZE)
            set(_libnncpu_exe_dir "${CMAKE_CURRENT_BINARY_DIR}/exe")
        else()
            set(_libnncpu_exe_dir "${PROJECT_SOURCE_DIR}/exe")
        endif()
        set_target_properties(llmcpu PROPERTIES
            OUTPUT_NAME llmcpu
            OUTPUT_NAME_DEBUG llmcpu-d
            RUNTIME_OUTPUT_DIRECTORY "${_libnncpu_exe_dir}"
            RUNTIME_OUTPUT_DIRECTORY_DEBUG "${_libnncpu_exe_dir}"
            RUNTIME_OUTPUT_DIRECTORY_RELEASE "${_libnncpu_exe_dir}"
            RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_libnncpu_exe_dir}"
            RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${_libnncpu_exe_dir}"
        )
    endif()

    # C programs on llmcpu.h alone, over the examples' host.
    if((PROJECT_IS_TOP_LEVEL OR DD_WORKSPACE_BUILD) AND LLMCPU_BUILD_EXAMPLES)
        libnncpu_example_host()
        foreach(example minimal embed function_call)
            string(REPLACE "_" "-" target "llmcpu-${example}")
            add_executable(${target} examples/${example}.c examples/example_llmcpu.c examples/example_llmcpu.h)
            target_link_libraries(${target} PRIVATE libllmcpu libnncpu_example_host)
            dd_c_target(${target})
            target_link_options(${target} PRIVATE ${LLMCPU_LINK_OPTIONS})
        endforeach()
    endif()
endif()

# ---- mlp ----------------------------------------------------------------------------------------------------------

if(LIBNNCPU_MLP)
    # Its public API is src/libmlp/mlp.h, over include/dd.h; mlp_model.h and mlp_base.h are internal.
    add_library(mlp STATIC
        src/libmlp/checkpoint.c
        src/libmlp/mlp.c
        src/libmlp/mlp.h
        src/libmlp/mlp_base.c
        src/libmlp/mlp_base.h
        src/libmlp/mlp_model.h
        src/libmlp/network.c
    )
    add_library(mlp::mlp ALIAS mlp)
    target_include_directories(mlp PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/libmlp>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    dd_c_target(mlp)
    if(NOT MSVC)
        target_link_libraries(mlp PRIVATE m)
    endif()
    # The numerics are scalar binary32 in a fixed order, the same on every compiler, which no fused multiply-add
    # and no fast-math reassociation may change, whatever flags a consumer builds the rest with.
    if(MSVC)
        target_compile_options(mlp PRIVATE /fp:precise)
    else()
        target_compile_options(mlp PRIVATE -ffp-contract=off -fno-fast-math)
    endif()

    install(TARGETS mlp EXPORT mlpTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    install(FILES src/libmlp/mlp.h include/dd.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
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
    if((PROJECT_IS_TOP_LEVEL OR DD_WORKSPACE_BUILD) AND MLP_BUILD_EXAMPLE)
        libnncpu_example_host()
        add_executable(fashion_mnist
            examples/fashion_mnist/dataset.c
            examples/fashion_mnist/dataset.h
            examples/fashion_mnist/main.c
        )
        target_link_libraries(fashion_mnist PRIVATE mlp::mlp libnncpu_example_host)
        if(NOT MSVC)
            target_link_libraries(fashion_mnist PRIVATE m)
        endif()
        dd_c_target(fashion_mnist)
    endif()
endif()

# ---- tests --------------------------------------------------------------------------------------------------------

# Only when built directly; a consumer that fetches libnncpu does not want its tests. None needs a model, a real
# dataset or the network, and none writes outside the build tree: the GGUF files the llmcpu suites read are built in
# memory - the app's write them into folders of their own under test-temp - and mlp's checkpoints are stored in memory
# files.
if((PROJECT_IS_TOP_LEVEL OR DD_WORKSPACE_BUILD) AND BUILD_TESTING)
    set(libnncpu_test_data "${CMAKE_CURRENT_SOURCE_DIR}/tests")

    if(TARGET libllmcpu)
        # The suites over llmcpu's public API and its internals. The fenced test host for the platform supplies
        # executable memory, a clock and a dispatch over the system's threads.
        if(WIN32)
            set(llmcpu_test_host tests/llmcpu_test_host_win.c)
        else()
            set(llmcpu_test_host tests/llmcpu_test_host_posix.c)
        endif()
        add_executable(llmcpu_tests
            tests/llmcpu_api_tests.c
            tests/llmcpu_gguf_tests.c
            tests/llmcpu_jit_tests.c
            tests/llmcpu_kernel_tests.c
            tests/llmcpu_model_tests.c
            tests/llmcpu_test_support.c
            tests/llmcpu_test_support.h
            tests/llmcpu_tests.h
            tests/llmcpu_tests_main.c
            tests/llmcpu_vocab_tests.c
            ${llmcpu_test_host}
        )
        if(WIN32)
            set_source_files_properties(${llmcpu_test_host} PROPERTIES COMPILE_DEFINITIONS WIN32_LEAN_AND_MEAN)
        else()
            set_source_files_properties(${llmcpu_test_host} PROPERTIES COMPILE_DEFINITIONS _DEFAULT_SOURCE)
            find_package(Threads REQUIRED)
            target_link_libraries(llmcpu_tests PRIVATE Threads::Threads m)
        endif()
        target_link_libraries(llmcpu_tests PRIVATE libllmcpu)
        dd_c_target(llmcpu_tests)
        foreach(suite api jit kernel gguf vocab model)
            add_test(NAME llmcpu-${suite} COMMAND llmcpu_tests --data "${libnncpu_test_data}" "llmcpu_${suite}.*")
            set_tests_properties(llmcpu-${suite} PROPERTIES TIMEOUT 300 LABELS "llmcpu;headless")
        endforeach()

        # The app's own cases, on llmcpu_app's sources and the same test support: the command line, models and the
        # files the app reads and writes, the chat and its console, and the diagnostics. Each suite runs in a folder of
        # its own in the build tree, where its cases make, and remove, their files.
        if(TARGET llmcpu_app)
            add_executable(llmcpu_app_tests
                tests/llmcpu_app_tests.c
                tests/llmcpu_app_tests.h
                tests/llmcpu_app_tests_main.c
                tests/llmcpu_test_support.c
                tests/llmcpu_test_support.h
                ${llmcpu_test_host}
            )
            target_link_libraries(llmcpu_app_tests PRIVATE llmcpu_app)
            if(NOT WIN32)
                target_link_libraries(llmcpu_app_tests PRIVATE Threads::Threads m)
            endif()
            dd_c_target(llmcpu_app_tests)
            foreach(suite cli models chat devtools)
                set(llmcpu_app_test_folder "${CMAKE_CURRENT_BINARY_DIR}/test-temp/llmcpu-app-${suite}")
                file(MAKE_DIRECTORY "${llmcpu_app_test_folder}")
                add_test(NAME llmcpu-app-${suite}
                    COMMAND llmcpu_app_tests --data "${libnncpu_test_data}" "llmcpu_app_${suite}.*"
                    WORKING_DIRECTORY "${llmcpu_app_test_folder}")
                set_tests_properties(llmcpu-app-${suite} PROPERTIES TIMEOUT 300 LABELS "llmcpu;headless")
            endforeach()
        endif()
    endif()

    if(TARGET mlp)
        add_executable(mlp_tests tests/mlp_tests.c tests/mlp_tests.h tests/mlp_tests_main.c)
        target_link_libraries(mlp_tests PRIVATE mlp::mlp)
        if(NOT MSVC)
            target_link_libraries(mlp_tests PRIVATE m)
        endif()
        dd_c_target(mlp_tests)
        foreach(suite model training checkpoint)
            add_test(NAME mlp-${suite} COMMAND mlp_tests --data "${libnncpu_test_data}" "mlp_${suite}.*")
            set_tests_properties(mlp-${suite} PROPERTIES TIMEOUT 120 LABELS "mlp;headless")
        endforeach()
    endif()

    # Each public header compiles alone, as C and as C++: a one-line source of each kind per header.
    set(libnncpu_public_headers)
    if(TARGET libllmcpu)
        list(APPEND libnncpu_public_headers llmcpu)
    endif()
    if(TARGET mlp)
        list(APPEND libnncpu_public_headers mlp)
    endif()
    set(libnncpu_header_sources)
    foreach(header IN LISTS libnncpu_public_headers)
        foreach(extension c cpp)
            set(source "${CMAKE_CURRENT_BINARY_DIR}/header-check/${header}_header.${extension}")
            file(CONFIGURE OUTPUT "${source}" CONTENT "#include \"${header}.h\"\n")
            list(APPEND libnncpu_header_sources "${source}")
        endforeach()
    endforeach()
    if(libnncpu_header_sources)
        add_library(libnncpu_header_check OBJECT ${libnncpu_header_sources})
        foreach(header IN LISTS libnncpu_public_headers)
            if(header STREQUAL "llmcpu")
                target_link_libraries(libnncpu_header_check PRIVATE libllmcpu)
            else()
                target_link_libraries(libnncpu_header_check PRIVATE mlp)
            endif()
        endforeach()
        dd_c_target(libnncpu_header_check)
        libnncpu_cxx_warnings(libnncpu_header_check)
    endif()

    # dd's docs/dd-h.md: this repository's dd.h and dd_test.h are the dd checkout's.
    add_test(NAME dd-h COMMAND "${CMAKE_COMMAND}" "-DROOT=${PROJECT_SOURCE_DIR}" -P "${PROJECT_SOURCE_DIR}/cmake/dd-h.cmake")
    set_tests_properties(dd-h PROPERTIES LABELS "headless")

    # dd's docs/build.md, "The checks": no C source of the libraries or the app calls the C runtime's allocator; their
    # memory comes from the caller's dd_allocator, and the app's from sys's heap. The check is cmake/alloc-sites.cmake,
    # run here in script mode.
    add_test(NAME alloc-sites
        COMMAND "${CMAKE_COMMAND}" "-DROOT=${CMAKE_CURRENT_SOURCE_DIR}"
                "-DDIRS=src/libllmcpu;src/libmlp;src/appllmcpu"
                "-DALLOWED="
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/alloc-sites.cmake")
    set_tests_properties(alloc-sites PROPERTIES LABELS "headless")

    # The example's own checks, on a small dataset shaped like Fashion-MNIST that CMake generates into a folder of the
    # run's own, removed when the checks are done (and rewritten by the next run if one was killed).
    if(TARGET fashion_mnist)
        set(fashion_mnist_data "${CMAKE_CURRENT_BINARY_DIR}/test-temp/fashion_mnist")
        add_test(NAME fashion_mnist.dataset
            COMMAND "${CMAKE_COMMAND}" "-DOUT_DIR=${fashion_mnist_data}"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/fashion_mnist_data.cmake")
        set_tests_properties(fashion_mnist.dataset PROPERTIES
            FIXTURES_SETUP fashion_mnist_data TIMEOUT 120 LABELS "mlp;headless")
        add_test(NAME fashion_mnist.cleanup COMMAND "${CMAKE_COMMAND}" -E rm -rf "${fashion_mnist_data}")
        set_tests_properties(fashion_mnist.cleanup PROPERTIES
            FIXTURES_CLEANUP fashion_mnist_data TIMEOUT 60 LABELS "mlp;headless")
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
