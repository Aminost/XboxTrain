cmake_minimum_required(VERSION 3.20)
project(xboxtrain CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Desktop server: D3D12 backend on Windows, CPU backend everywhere.
add_executable(xboxtrain_server src/main_desktop.cpp)
target_include_directories(xboxtrain_server PRIVATE src)

if (WIN32)
  target_compile_definitions(xboxtrain_server PRIVATE XBT_HAVE_D3D12 NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(xboxtrain_server PRIVATE d3d12 dxgi ws2_32)

  # Compile shaders with DXC (ships with the Windows SDK).
  find_program(DXC dxc HINTS "$ENV{WindowsSdkVerBinPath}/x64" REQUIRED)
  set(SH ${CMAKE_CURRENT_SOURCE_DIR}/shaders)
  set(OUT ${CMAKE_CURRENT_BINARY_DIR}/shaders)
  file(MAKE_DIRECTORY ${OUT})
  set(CSO
    "matmul|${SH}/matmul.hlsl|main|cs_6_0|"
    "matmul_h|${SH}/matmul.hlsl|main|cs_6_2|-DXBT_HALF;-enable-16bit-types"
    "copy|${SH}/elementwise.hlsl|copy_cs|cs_6_0|"
    "relu_bwd|${SH}/elementwise.hlsl|relu_bwd_cs|cs_6_0|"
    "bias_grad|${SH}/elementwise.hlsl|bias_grad_cs|cs_6_0|"
    "softmax_ce|${SH}/elementwise.hlsl|softmax_ce_cs|cs_6_0|"
    "adam|${SH}/elementwise.hlsl|adam_cs|cs_6_0|")
  set(ALL_CSO)
  foreach(entry ${CSO})
    string(REPLACE "|" ";" f "${entry}")
    list(GET f 0 name)
    list(GET f 1 src)
    list(GET f 2 ep)
    list(GET f 3 prof)
    list(LENGTH f n)
    set(extra "")
    if (n GREATER 4)
      list(GET f 4 extra)
    endif()
    add_custom_command(OUTPUT ${OUT}/${name}.cso
      COMMAND ${DXC} -T ${prof} -E ${ep} -O3 ${extra} -Fo ${OUT}/${name}.cso ${src}
      DEPENDS ${src} ${SH}/common.hlsli VERBATIM)
    list(APPEND ALL_CSO ${OUT}/${name}.cso)
  endforeach()
  add_custom_target(shaders ALL DEPENDS ${ALL_CSO})
  add_dependencies(xboxtrain_server shaders)
endif()
