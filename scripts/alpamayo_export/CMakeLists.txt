# pai_action_loop (design D7). run_alpamayo_export.sh copies this file with pai_action_loop.cpp into
# examples/pai_action_loop/ of the Edge-LLM checkout at its tag, and adds add_subdirectory(pai_action_loop) to
# examples/CMakeLists.txt. The links and includes are the same as upstream action_inference
# (examples/multimodal/CMakeLists.txt).
add_executable(pai_action_loop pai_action_loop.cpp)
target_link_libraries(pai_action_loop PRIVATE edgellmCore exampleUtils commonLibraryExt)
target_include_directories(
  pai_action_loop
  PRIVATE ${COMMON_INCLUDE_DIRS} ${CMAKE_SOURCE_DIR}/examples/utils)
add_cross_build_link_options(pai_action_loop)
# No RUNPATH into the build tree: the loader finds the libraries only in runtime/lib (LD_LIBRARY_PATH, set for the
# loop process only) and in the system paths.
set_target_properties(pai_action_loop PROPERTIES SKIP_BUILD_RPATH TRUE)
