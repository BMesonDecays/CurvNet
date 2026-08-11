cmake_minimum_required(VERSION 3.20)
project(CurvNet LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_OBJCXX_FLAGS_RELEASE "-O3")

# ---- ROOT -------------------------------------------------------------------
find_package(ROOT REQUIRED COMPONENTS Core RIO Tree TreePlayer Hist Graf Gpad Postscript Imt MathCore TMVA)

# ---- Apple frameworks -------------------------------------------------------
find_library(METAL_FRAMEWORK Metal REQUIRED)
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)

add_executable(curvnet
  src/main.cxx
  src/Data.cxx
  src/Metrics.cxx
  src/Scores.cxx
  src/Bdt.cxx
  src/GpuBdt.cxx
  src/Plots.cxx
  src/Trainer.cxx
  src/Net.cxx
  src/Metal.mm
)

target_include_directories(curvnet PRIVATE include ${ROOT_INCLUDE_DIRS})
target_link_libraries(curvnet PRIVATE
  ROOT::Core ROOT::RIO ROOT::Tree ROOT::TreePlayer ROOT::Hist
  ROOT::Graf ROOT::Gpad ROOT::Postscript ROOT::Imt ROOT::MathCore ROOT::TMVA
  ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK}
)

# The Metal shader is compiled at run time from source: the offline `metal`
# toolchain is an optional Xcode component and is frequently absent, whereas the
# runtime compiler ships with the OS. Bake in the source location.
target_compile_definitions(curvnet PRIVATE
  CURVNET_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
)

# Objective-C++ needs ARC off (we manage lifetimes explicitly) and the same
# include path as the C++ sources.
set_source_files_properties(src/Metal.mm PROPERTIES
  COMPILE_FLAGS "-fno-objc-arc"
)
