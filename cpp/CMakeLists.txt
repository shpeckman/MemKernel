cmake_minimum_required(VERSION 3.18)
project(memkernel_cpp LANGUAGES C CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "MemKernel builds on Linux only")
endif()

option(MK_BUILD_PYTHON "Build Python nanobind module" ON)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Only what include/memkernel.h marks with MK_API is exported. Anything else could be replaced by a
# function of the same name in the host program (its own sha256_init, for example).
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

# Limits the exports of a library to names matching `pattern`: C++ standard library templates
# stay visible in spite of the settings above.
function(mk_export_only target pattern)
    set(_map "${CMAKE_CURRENT_BINARY_DIR}/${target}.map")
    file(WRITE "${_map}" "{ global: ${pattern}; local: *; };\n")
    target_link_options(${target} PRIVATE "LINKER:--version-script=${_map}")
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${_map}")
endfunction()

get_filename_component(_DEFAULT_LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../llama.cpp" ABSOLUTE)
set(LLAMA_CPP_DIR "${_DEFAULT_LLAMA_DIR}" CACHE PATH "Path to local llama.cpp fork")
set(LLAMA_CPP_BUILD_DIR "${LLAMA_CPP_DIR}/build-memkernel" CACHE PATH "Path to built llama.cpp directory")

set(LLAMA_BIN_DIR "${LLAMA_CPP_BUILD_DIR}/bin")
set(_LLAMA_LIB_HINTS
    "${LLAMA_BIN_DIR}"
    "${LLAMA_CPP_BUILD_DIR}/src"
    "${LLAMA_CPP_BUILD_DIR}/ggml/src"
)
find_library(LLAMA_LIB llama PATHS ${_LLAMA_LIB_HINTS} NO_DEFAULT_PATH REQUIRED)
find_library(GGML_LIB ggml PATHS ${_LLAMA_LIB_HINTS} NO_DEFAULT_PATH REQUIRED)
find_library(GGML_BASE_LIB ggml-base PATHS ${_LLAMA_LIB_HINTS} NO_DEFAULT_PATH REQUIRED)

set(MK_SYS_LIBS pthread dl)

# Run-time search path that means "the directory of this binary"
set(MK_RPATH_SELF "$ORIGIN")

# Core object library shared by both the C11 library `memkernel` and the Python `_native` extension
set(MK_CORE_SOURCES
    src/mk_llama.cpp
    src/mk_text.cpp
    src/mk_npz.cpp
    src/mk_store.cpp
    src/mk_llm.cpp
    src/mk_ops.cpp
    src/mk_session.cpp
    third_party/miniz/miniz.c
    "${LLAMA_CPP_DIR}/vendor/hash/sha256/sha256.c"
)

add_library(memkernel_core OBJECT ${MK_CORE_SOURCES})
target_include_directories(memkernel_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/miniz"
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
)
target_include_directories(memkernel_core PRIVATE
    "${LLAMA_CPP_DIR}/src"
    "${LLAMA_CPP_DIR}/vendor"
    "${LLAMA_CPP_DIR}/vendor/hash"
)
target_compile_definitions(memkernel_core PRIVATE
    MINIZ_NO_STDIO
    MINIZ_NO_ARCHIVE_APIS
    MINIZ_NO_TIME
    MINIZ_NO_ZLIB_COMPATIBLE_NAMES
)
target_compile_options(memkernel_core PRIVATE -Wall -Wextra -Wno-unused-parameter)
set_source_files_properties(
    third_party/miniz/miniz.c
    "${LLAMA_CPP_DIR}/vendor/hash/sha256/sha256.c"
    PROPERTIES COMPILE_OPTIONS "-w"
)

# Shared C11 ABI library (`libmemkernel.so`)
add_library(memkernel SHARED
    src/mk_capi.cpp
    $<TARGET_OBJECTS:memkernel_core>
)
target_include_directories(memkernel PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
)
target_include_directories(memkernel PRIVATE
    "${LLAMA_CPP_DIR}/vendor"
)
target_link_libraries(memkernel PUBLIC
    "${LLAMA_LIB}"
    "${GGML_LIB}"
    "${GGML_BASE_LIB}"
    ${MK_SYS_LIBS}
)
target_compile_options(memkernel PRIVATE -Wall -Wextra -Wno-unused-parameter)
mk_export_only(memkernel "mk_*")
set_target_properties(memkernel PROPERTIES
    BUILD_RPATH "${MK_RPATH_SELF};${LLAMA_BIN_DIR}"
    INSTALL_RPATH "${MK_RPATH_SELF};${LLAMA_BIN_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)

# Pure C11 ABI smoke & concurrency test (verifies include/memkernel.h contains zero C++ types)
add_executable(test_capi tests/test_capi.c)
set_target_properties(test_capi PROPERTIES C_EXTENSIONS OFF)
target_link_libraries(test_capi PRIVATE memkernel pthread m)
target_compile_options(test_capi PRIVATE -Wall -Wextra -Werror -Wpedantic)
set_target_properties(test_capi PROPERTIES
    BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR};${LLAMA_BIN_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)

# Python nanobind module (`memkernel._native`)
if(MK_BUILD_PYTHON)
    find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE NB_DIR
        RESULT_VARIABLE NB_RC
    )
    if(NOT NB_RC EQUAL 0)
        message(FATAL_ERROR "nanobind not found for ${Python_EXECUTABLE}")
    endif()
    list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_native
        bindings/py_memkernel.cpp
        $<TARGET_OBJECTS:memkernel_core>
    )
    target_include_directories(_native PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${LLAMA_CPP_DIR}/include"
        "${LLAMA_CPP_DIR}/ggml/include"
        "${LLAMA_CPP_DIR}/vendor"
    )
    target_link_libraries(_native PRIVATE
        "${LLAMA_LIB}"
        "${GGML_LIB}"
        "${GGML_BASE_LIB}"
        ${MK_SYS_LIBS}
    )
    target_compile_options(_native PRIVATE -Wall -Wextra -Wno-unused-parameter)
    mk_export_only(_native "PyInit__native")
    set(_PY_OUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../memkernel")
    set_target_properties(_native PROPERTIES
        BUILD_RPATH "${MK_RPATH_SELF};${LLAMA_BIN_DIR};${CMAKE_CURRENT_BINARY_DIR}"
        INSTALL_RPATH "${MK_RPATH_SELF};${LLAMA_BIN_DIR}"
        LIBRARY_OUTPUT_DIRECTORY "${_PY_OUT_DIR}"
    )
endif()
