# Runs the Fashion-MNIST example on the generated dataset (fashion_mnist_data.cmake) and checks what it prints. CTest
# runs this once per case.
#
#   cmake -DEXAMPLE=<fashion_mnist> -DCASE=<case> -DTRAIN_CSV=<file> -DTEST_CSV=<file> -P fashion_mnist_smoke.cmake

set(accuracy_pattern "\\[EVALUATION\\][^\n]*\\[ACCURACY[ ]*([0-9]+) out of[ ]*([0-9]+)\\]")

macro(run_example result_var output_var)
    execute_process(
        COMMAND "${EXAMPLE}" --train "${TRAIN_CSV}" --test "${TEST_CSV}" --epochs 20 --seed 12345 ${ARGN}
        RESULT_VARIABLE ${result_var}
        OUTPUT_VARIABLE ${output_var}
        ERROR_VARIABLE example_stderr)
    string(APPEND ${output_var} "${example_stderr}")
endmacro()

if(CASE STREQUAL "runs")
    run_example(result output)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "fashion_mnist exited with ${result}\n${output}")
    endif()

elseif(CASE STREQUAL "loads")
    run_example(result output)
    if(NOT output MATCHES "out of 400\\]")
        message(FATAL_ERROR "Training did not report its 400 samples\n${output}")
    endif()

elseif(CASE STREQUAL "accuracy")
    run_example(result output)
    if(NOT output MATCHES "${accuracy_pattern}")
        message(FATAL_ERROR "No [EVALUATION] accuracy line in the output\n${output}")
    endif()
    set(correct ${CMAKE_MATCH_1})
    set(total ${CMAKE_MATCH_2})
    if(NOT total EQUAL 200)
        message(FATAL_ERROR "Expected 200 evaluation samples, saw ${total}")
    endif()
    # A regression tripwire rather than a quality bar: a broken forward or backward pass falls far below it.
    if(correct LESS 150)
        message(FATAL_ERROR "Accuracy ${correct} / ${total} is below the floor of 150\n${output}")
    endif()
    message(STATUS "accuracy ${correct} / ${total}")

elseif(CASE STREQUAL "reproducible")
    run_example(first_result first_output)
    run_example(second_result second_output)
    string(REGEX MATCH "${accuracy_pattern}" first_line "${first_output}")
    string(REGEX MATCH "${accuracy_pattern}" second_line "${second_output}")
    if(NOT first_line)
        message(FATAL_ERROR "No [EVALUATION] accuracy line in the output\n${first_output}")
    endif()
    if(NOT first_line STREQUAL second_line)
        message(FATAL_ERROR "Seeded runs diverged:\n  ${first_line}\n  ${second_line}")
    endif()

elseif(CASE STREQUAL "rejects-invalid-topology")
    run_example(result output --hidden 0,50)
    if(result EQUAL 0)
        message(FATAL_ERROR "A hidden layer of no units was accepted\n${output}")
    endif()

else()
    message(FATAL_ERROR "Unknown CASE '${CASE}'")
endif()
