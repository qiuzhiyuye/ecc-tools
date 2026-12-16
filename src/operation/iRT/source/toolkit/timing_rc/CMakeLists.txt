add_library(irt_timing_rc
    ${IRT_TOOLKIT}/timing_rc/TimingRCGradient.cpp
)

target_include_directories(irt_timing_rc
    PUBLIC
    ${IRT_TOOLKIT}/timing_rc
)
