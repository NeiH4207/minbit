cmake_minimum_required(VERSION 3.16)
project(minbit VERSION 3.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(MINBIT_NATIVE_OPT "Enable -mcpu=native / -march=native / /arch:AVX2 host tuning" ON)
option(MINBIT_BUILD_SHARED "Build shared library (libminbit.so/.dylib/minbit.dll)" ON)
option(MINBIT_BUILD_STATIC "Build static library (libminbit.a/minbit_static.lib)" ON)
option(MINBIT_BUILD_TESTS  "Build C++ and C11 test suites" ON)

find_package(Threads REQUIRED)
include(GNUInstallDirs)

function(minbit_apply_cxx_flags target opt_level)
    if(MSVC)
        target_compile_options(${target} PRIVATE /O2 /W4 /EHsc)
        target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS)
        if(MINBIT_NATIVE_OPT AND (CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|X64"))
            target_compile_options(${target} PRIVATE /arch:AVX2)
        endif()
    else()
        target_compile_options(${target} PRIVATE ${opt_level} -Wall -Wextra -Wpedantic)
        if(MINBIT_NATIVE_OPT)
            if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
                target_compile_options(${target} PRIVATE -mcpu=native)
            else()
                target_compile_options(${target} PRIVATE -march=native)
            endif()
        endif()
    endif()
endfunction()

# Static library (libminbit.a / minbit_static.lib)
if(MINBIT_BUILD_STATIC)
    add_library(minbit_static STATIC src/c_api.cpp)
    set_target_properties(minbit_static PROPERTIES
        OUTPUT_NAME minbit
        POSITION_INDEPENDENT_CODE ON
    )
    if(MSVC)
        set_target_properties(minbit_static PROPERTIES OUTPUT_NAME minbit_static)
    endif()
    target_include_directories(minbit_static
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(minbit_static PUBLIC Threads::Threads)
    minbit_apply_cxx_flags(minbit_static -O3)
    add_library(minbit::static ALIAS minbit_static)
endif()

# Shared library (libminbit.dylib / libminbit.so / minbit.dll)
if(MINBIT_BUILD_SHARED)
    add_library(minbit_shared SHARED src/c_api.cpp)
    set_target_properties(minbit_shared PROPERTIES
        OUTPUT_NAME minbit
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    target_compile_definitions(minbit_shared PRIVATE MINBIT_BUILDING_SHARED)
    target_include_directories(minbit_shared
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(minbit_shared PRIVATE Threads::Threads)
    minbit_apply_cxx_flags(minbit_shared -O3)
    add_library(minbit::shared ALIAS minbit_shared)
    add_library(minbit::minbit ALIAS minbit_shared)
elseif(MINBIT_BUILD_STATIC)
    add_library(minbit::minbit ALIAS minbit_static)
endif()

# CLI executable
add_executable(minbit src/main.cpp)
target_include_directories(minbit PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(minbit PRIVATE Threads::Threads)
minbit_apply_cxx_flags(minbit -O3)

# Unit & API tests
if(MINBIT_BUILD_TESTS)
    enable_testing()

    add_executable(test_minbit tests/test_minbit.cpp)
    target_include_directories(test_minbit PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_minbit PRIVATE Threads::Threads)
    minbit_apply_cxx_flags(test_minbit -O2)
    add_test(NAME minbit_cpp_unit_tests COMMAND test_minbit)

    if(MINBIT_BUILD_SHARED)
        add_executable(test_c_api tests/test_c_api.c)
        target_link_libraries(test_c_api PRIVATE minbit_shared)
        if(WIN32)
            target_compile_definitions(test_c_api PRIVATE MINBIT_USE_SHARED)
        endif()
        if(MSVC)
            target_compile_options(test_c_api PRIVATE /W4)
        else()
            target_compile_options(test_c_api PRIVATE -O2 -Wall -Wextra -Wpedantic -Werror)
        endif()
        add_test(NAME minbit_c11_api_tests COMMAND test_c_api)
    elseif(MINBIT_BUILD_STATIC)
        add_executable(test_c_api tests/test_c_api.c)
        target_link_libraries(test_c_api PRIVATE minbit_static)
        if(NOT MSVC)
            target_compile_options(test_c_api PRIVATE -O2 -Wall -Wextra -Wpedantic -Werror)
        endif()
        add_test(NAME minbit_c11_api_tests COMMAND test_c_api)
    endif()
endif()

# Install rules
install(TARGETS minbit RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/minbit.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
if(MINBIT_BUILD_STATIC)
    install(TARGETS minbit_static ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()
if(MINBIT_BUILD_SHARED)
    install(TARGETS minbit_shared
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
endif()
