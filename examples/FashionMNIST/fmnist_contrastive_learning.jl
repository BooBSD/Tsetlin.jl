include("../../src/Tsetlin.jl")

import Pkg
[Base.find_package(p) === nothing && Pkg.add(p) for p in ["MLDatasets"]]

using Dates
using Random
using Serialization
using Base.Threads
using Printf: @printf
using MLDatasets: MNIST, FashionMNIST
using .Tsetlin: TMClassifier, InputVector, InputBatch, train!, unzip, vote, accuracy, literals_sum, booleanize


# const DATASET = MNIST
const DATASET = FashionMNIST
const RANDOM_NEGATIVE_SAMPLE = false
# const THRESHOLDS = (0.2)                # 1-bit booleanization
const THRESHOLDS = (0, 0.25, 0.5, 0.75) # 4-bit booleanization

# const CLAUSES = 10
# const T = 10
# const S = 5000
# const L = 120
# const LF = 100

const CLAUSES = 100
const T = 27
const S = 10000
const L = 150
const LF = 75

# const CLAUSES = 2560
# const T = 45
# const S = 15000 # 8000
# const L = 16
# const LF = 8

const STATES_NUM = 256
const INCLUDE_LIMIT = 128
const EPOCHS = 1000


@inline function mix_target!(result::InputVector, x::AbstractVector{UInt64}, target::BitVector)
    @inbounds @simd for i in eachindex(x)
        result[i] = x[i] ⊻ target.chunks[i]
    end
end


@inline function get_negative_idx(ys::AbstractVector{Int}, target::Int)::Int
    n = length(ys)
    while true
        idx = rand(1:n)
        @inbounds if ys[idx] != target
            return idx
        end
    end
end


x_train, y_train = unzip([DATASET(:train)...])
x_test, y_test = unzip([DATASET(:test)...])

X_train = InputBatch([booleanize(x, THRESHOLDS...) for x in x_train])
X_test = InputBatch([booleanize(x, THRESHOLDS...) for x in x_test])

input_size = length(first(x_train)) * length(THRESHOLDS)

targets_length = length(unique(y_train))
hv_targets = Dict{Int, BitVector}()
for y in unique(y_train)
    hv_targets[y] = bitrand(input_size)
end


function main()
    x_sample = InputVector(input_size)
    mix_target!(x_sample, view(X_train, :, 1), first(values(hv_targets)))
    tm = TMClassifier(input_size, [true, false], CLAUSES, T, S, L, LF, states_num=STATES_NUM, include_limit=INCLUDE_LIMIT)
    density = round(sum(count_ones, x_sample) / input_size * 100, digits=2)
    println("\nClasses: $(tm.classes_num), clauses: $(tm.clauses_num), T: $(tm.T), S: $(tm.S), L: $(tm.L), LF: $(tm.LF), state range: 0-$(tm.state_max), include limit: $(tm.include_limit).")
    println("Input vector size: $(input_size) bits, density: $(density)%, training dataset size: $(length(y_train)), testing dataset size: $(length(y_test)).")
    println("Expected average clause literal density: $(round(tm.L / input_size * 100, digits=2))%. Using literals index: false.")
    println("Running in $(nthreads()) threads. Training over $(EPOCHS) epochs:\n")

    n_default = Threads.nthreads(:default)
    n_interact = Threads.nthreads(:interactive)
    results = [InputVector(input_size) for _ in 1:n_default]
    best_acc = 0.0
    all_time = @elapsed begin
        @inbounds for e in 1:EPOCHS
            training_time = @elapsed begin
                @threads for i in randperm(length(y_train))
                    x = view(X_train, :, i)
                    y = y_train[i]
                    tid = Threads.threadid() - n_interact
                    res = results[tid]
                    mix_target!(res, x, hv_targets[y])
                    train!(tm, res, true)
                    if RANDOM_NEGATIVE_SAMPLE
                        neg_idx = get_negative_idx(y_train, y)
                        mix_target!(res, x, hv_targets[y_train[neg_idx]])
                        train!(tm, res, false)
                    else
                        @inbounds for (cls, hv_target) in hv_targets
                            if cls != y
                                mix_target!(res, x, hv_targets[cls])
                                train!(tm, res, false)
                            end
                        end
                    end
                end
            end
            testing_time = @elapsed begin
                _, len = size(X_test)
                predicted::Vector{Int} = Vector{Int}(undef, len)
                @threads for i in 1:len
                    x = view(X_test, :, i)
                    tid = Threads.threadid() - n_interact
                    res = results[tid]
                    best_vote = typemin(Int64)
                    best_cls = typemin(Int)
                    @inbounds for (cls, hv_target) in hv_targets
                        mix_target!(res, x, hv_target)
                        pos, neg = vote(tm, tm.clauses, res)
                        v = pos - neg
                        is_better = v > best_vote
                        best_cls = ifelse(is_better, cls, best_cls)
                        best_vote = ifelse(is_better, v, best_vote)
                    end
                    predicted[i] = best_cls
                end
                acc = accuracy(y_test, predicted)
                best_acc = ifelse(acc > best_acc, acc, best_acc)
            end
            @printf("#%s  Accuracy: %.2f%%  Best: %.2f%%  Training: %.3fs  Testing: %.3fs\n", e, acc * 100, best_acc * 100, training_time, testing_time)
        end
    end
    elapsed = Time(0) + Second(round(Int, all_time))
    average_clause_density = round((literals_sum(tm) / (tm.classes_num * tm.clauses_num * 2)) / input_size * 100, digits=2)
    println("\n$(EPOCHS) epochs done in $(elapsed).")
    println("Classes: $(tm.classes_num), clauses: $(tm.clauses_num), T: $(tm.T), S: $(tm.S), L: $(tm.L), LF: $(tm.LF), state range: 0-$(tm.state_max), include limit: $(tm.include_limit).")
    println("Input vector size: $(input_size) bits, density: $(density)%, training dataset size: $(length(y_train)), testing dataset size: $(length(y_test)).")
    println("Average clause literal density: $(average_clause_density)%. Using literals index: false.\n")
end


main()
