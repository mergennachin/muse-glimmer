cmake_minimum_required(VERSION 3.26)
project(muse_glimmer_package LANGUAGES C CXX)

if(NOT EXECUTORCH_SOURCE_DIR)
  message(FATAL_ERROR "EXECUTORCH_SOURCE_DIR must name the ExecuTorch checkout")
endif()

# The native engine reads .ptn archives with libzip. Build it statically, with
# none of its optional compression or crypto dependencies.
if(EXECUTORCH_BUILD_NATIVE)
  include(FetchContent)
  FetchContent_Declare(
    libzip
    URL https://github.com/nih-at/libzip/releases/download/v1.12.1/libzip-1.12.1.tar.gz
    URL_HASH SHA256=3b66fe92cbc768d8d4d16e1427bfb7399e15d9c2795c2fc482e7b30a6332a422
  )
  block()
    set(BUILD_SHARED_LIBS OFF)
    foreach(
      option IN
      ITEMS ENABLE_COMMONCRYPTO
            ENABLE_GNUTLS
            ENABLE_OPENSSL
            ENABLE_WINDOWS_CRYPTO
            ENABLE_BZIP2
            ENABLE_LZMA
            ENABLE_ZSTD
            BUILD_TOOLS
            BUILD_REGRESS
            BUILD_OSSFUZZ
            BUILD_EXAMPLES
            BUILD_DOC
            LIBZIP_DO_INSTALL
    )
      set(${option} OFF)
    endforeach()
    FetchContent_MakeAvailable(libzip)
  endblock()
  file(WRITE "${CMAKE_FIND_PACKAGE_REDIRECTS_DIR}/libzip-config.cmake"
       "if(NOT TARGET libzip::zip)\n  message(FATAL_ERROR \"Missing libzip::zip target\")\nendif()\n")
endif()

# Consume upstream targets directly, without building/installing the full SDK.
set(CMAKE_SKIP_INSTALL_RULES ON)
add_subdirectory("${EXECUTORCH_SOURCE_DIR}" executorch EXCLUDE_FROM_ALL)

# The standalone model looks up installed packages. CMake's package redirects
# let it consume the targets above without installing an SDK or editing upstream.
foreach(package IN ITEMS executorch gflags)
  file(WRITE "${CMAKE_FIND_PACKAGE_REDIRECTS_DIR}/${package}-config.cmake"
       "if(NOT TARGET ${package})\n  message(FATAL_ERROR \"Missing ${package} target\")\nendif()\n")
endforeach()
add_subdirectory(
  "${EXECUTORCH_SOURCE_DIR}/examples/models/muse-glimmer"
  examples/models/muse-glimmer-batching EXCLUDE_FROM_ALL
)
