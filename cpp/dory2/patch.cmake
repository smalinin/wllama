# Dory2 changes internal headers shared by all model translation units.
# Build a private copy so that the pinned submodule stays unmodified.
set(WLLAMA_LLAMA_DIR "${CMAKE_CURRENT_BINARY_DIR}/dory2/llama.cpp")
set(upstream "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp")
set(patch "${CMAKE_CURRENT_LIST_DIR}/runtime.patch")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${patch}")
foreach(entry CMakeLists.txt LICENSE cmake include src ggml vendor licenses)
    file(COPY "${upstream}/${entry}" DESTINATION "${WLLAMA_LLAMA_DIR}")
endforeach()
execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}"
        git apply --no-index "${patch}"
    WORKING_DIRECTORY "${WLLAMA_LLAMA_DIR}"
    COMMAND_ERROR_IS_FATAL ANY)
configure_file("${CMAKE_CURRENT_LIST_DIR}/dory2.cpp" "${WLLAMA_LLAMA_DIR}/src/models/dory2.cpp" COPYONLY)
