include("../../src/Tsetlin.jl")

import Pkg
[Base.find_package(p) === nothing && Pkg.add(p) for p in ["MLDatasets"]]

using Dates
using Random
using Serialization
using Base.Threads
using Printf: @printf
using MLDatasets: MNIST, FashionMNIST
using .Tsetlin: TMClassifier, InputVector, train!, unzip, vote, accuracy, literals_sum


# const DATASET = MNIST
const DATASET = FashionMNIST
const HV_PATH = joinpath(tempdir(), "hvectors_fmnist")
const DATASET_PATH = joinpath(tempdir(), "dataset_fmnist")
const BUNDLE_ACC_TYPE = Int16
const HV_DIMENSIONS = 1024 * 64
const RANDOM_NEGATIVE_SAMPLE = false
const HORIZONTAL_FLIP_AUGMENTATION = false
const DATASET_CACHING = false

const X = 28
const Y = 28
const HV_NUMBERS = X + Y

const CLAUSES = 128
const T = 1024 * 2
const S = 1024 * 64
const L = 1024 * 32
const LF = 1024 * 32

# const CLAUSES = 512
# const T = 1024 * 4
# const S = 1024 * 64
# const L = 1024 * 32
# const LF = 1024 * 32

const STATES_NUM = 64000
const INCLUDE_LIMIT = 32000
const EPOCHS = 1000


function bundle(
    acc::Memory{BUNDLE_ACC_TYPE},
    image::Matrix{BUNDLE_ACC_TYPE},
    hvectors::Memory{InputVector},
)::InputVector
    fill!(acc, zero(BUNDLE_ACC_TYPE))
    result = InputVector(HV_DIMENSIONS)
    X, Y = size(image)
    @inbounds for x in 1:X
        hv_x_chunks = hvectors[x]
        for y in 1:Y
            hv_y_chunks = hvectors[X + y]
            weight = image[x, y]
            w_pos = weight
            w_neg = -weight
            for c in eachindex(result)
                chunk = hv_x_chunks[c] ⊻ hv_y_chunks[c]
                base = c * 64 - 63
                @simd for j in 0:63
                    a = base + j
                    pos = ((chunk >> j) & 1) == 1
                    acc[a] += ifelse(pos, w_pos, w_neg)
                end
            end
        end
    end
    zero_val = zero(BUNDLE_ACC_TYPE)
    @inbounds for c in eachindex(result)
        chunk = zero(UInt64)
        base = c * 64 - 63
        @simd for j in 0:63
            a = base + j
            val = acc[a]
            bit = ifelse(val != zero_val, val > zero_val, iseven(a))
            chunk |= (UInt64(bit) << j)
        end
        result[c] = chunk
    end
    return result
end


@inline function mix_target!(result::InputVector, x::InputVector, target::InputVector)
    @inbounds @simd for i in eachindex(result)
        result[i] = x[i] ⊻ target[i]
    end
end


@inline function get_negative_hv(hvs::Dict{Int, InputVector}, target::Int)::InputVector
    @inbounds while true
        cls, hv = rand(hvs)
        if cls != target
            return hv
        end
    end
end


if DATASET_CACHING
    print("\nLoading cached dataset... ")
    hv_targets = deserialize(HV_PATH)
    X_train, y_train, X_test, y_test = deserialize(DATASET_PATH)
    println("Done.")
else
    print("\nPreparing dataset... ")
    if HORIZONTAL_FLIP_AUGMENTATION
        X_train, y_train = DATASET(:train, Tx=BUNDLE_ACC_TYPE)[:]
        x_train = cat(X_train, reverse(X_train, dims=1), dims=3)
        x_train = [x_train[:, :, i] for i in 1:size(x_train)[3]]
        y_train = vcat(y_train, y_train)
    else
        x_train, y_train = unzip([DATASET(:train, Tx=BUNDLE_ACC_TYPE)...])
    end
    x_test, y_test = unzip([DATASET(:test, Tx=BUNDLE_ACC_TYPE)...])
    n_default = Threads.nthreads(:default)
    n_interact = Threads.nthreads(:interactive)
    prepare_time = @elapsed begin
        targets_length = length(unique(y_train))
        hv_targets = Dict{Int, InputVector}()
        for y in unique(y_train)
            hv_targets[y] = InputVector(bitrand(HV_DIMENSIONS), copy=false)
        end
        serialize(HV_PATH, hv_targets)

        hvectors = Memory{InputVector}(undef, HV_NUMBERS)
        for i in 1:HV_NUMBERS
            hvectors[i] = InputVector(bitrand(HV_DIMENSIONS), copy=false)
        end

        X_train = Vector{InputVector}(undef, length(x_train))
        X_test = Vector{InputVector}(undef, length(x_test))
        accs = [Memory{BUNDLE_ACC_TYPE}(undef, HV_DIMENSIONS) for _ in 1:n_default]
        @threads for i in eachindex(x_train)
            tid = Threads.threadid() - n_interact
            X_train[i] = bundle(accs[tid], x_train[i], hvectors)
        end
        @threads for i in eachindex(x_test)
            tid = Threads.threadid() - n_interact
            X_test[i] = bundle(accs[tid], x_test[i], hvectors)
        end
    end
    serialize(DATASET_PATH, (X_train, y_train, X_test, y_test))
    println("Done. Elapsed in $(Time(0) + Second(round(Int, prepare_time))).")
end


function main()
    x_sample = InputVector(HV_DIMENSIONS)
    mix_target!(x_sample, X_train[1], first(values(hv_targets)))
    tm = TMClassifier(HV_DIMENSIONS, [true, false], CLAUSES, T, S, L, LF, states_num=STATES_NUM, include_limit=INCLUDE_LIMIT)
    density = round(sum(count_ones, x_sample) / HV_DIMENSIONS * 100, digits=2)
    println("\nClasses: $(tm.classes_num), clauses: $(tm.clauses_num), T: $(tm.T), S: $(tm.S), L: $(tm.L), LF: $(tm.LF), state range: 0-$(tm.state_max), include limit: $(tm.include_limit).")
    println("Input vector size: $(HV_DIMENSIONS) bits, density: $(density)%, training dataset size: $(length(y_train)), testing dataset size: $(length(y_test)).")
    println("Expected average clause literal density: $(round(tm.L / HV_DIMENSIONS * 100, digits=2))%. Using literals index: false.")
    println("Running in $(nthreads()) threads. Training over $(EPOCHS) epochs:\n")

    n_default = Threads.nthreads(:default)
    n_interact = Threads.nthreads(:interactive)
    results = [InputVector(HV_DIMENSIONS) for _ in 1:n_default]
    best_acc = 0.0
    all_time = @elapsed begin
        @inbounds for e in 1:EPOCHS
            training_time = @elapsed begin
                @threads for i in randperm(length(y_train))
                    x = X_train[i]
                    y = y_train[i]
                    tid = Threads.threadid() - n_interact
                    res = results[tid]
                    mix_target!(res, x, hv_targets[y])
                    train!(tm, res, true)
                    if RANDOM_NEGATIVE_SAMPLE
                        mix_target!(res, x, get_negative_hv(hv_targets, y))
                        train!(tm, res, false)
                    else
                        for (cls, hv_target) in hv_targets
                            if cls != y
                                mix_target!(res, x, hv_target)
                                train!(tm, res, false)
                            end
                        end
                    end
                end
            end
            testing_time = @elapsed begin
                len = length(X_test)
                predicted::Vector{Int} = Vector{Int}(undef, len)
                @threads for i in 1:len
                    x = X_test[i]
                    tid = Threads.threadid() - n_interact
                    res = results[tid]
                    best_vote = typemin(Int64)
                    best_cls = typemin(Int)
                    for (cls, hv_target) in hv_targets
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
    average_clause_density = round((literals_sum(tm) / (tm.classes_num * tm.clauses_num * 2)) / HV_DIMENSIONS * 100, digits=2)
    println("\n$(EPOCHS) epochs done in $(elapsed).")
    println("Classes: $(tm.classes_num), clauses: $(tm.clauses_num), T: $(tm.T), S: $(tm.S), L: $(tm.L), LF: $(tm.LF), state range: 0-$(tm.state_max), include limit: $(tm.include_limit).")
    println("Input vector size: $(HV_DIMENSIONS) bits, density: $(density)%, $(length(y_train)), testing dataset size: $(length(y_test)).")
    println("Average clause literal density: $(average_clause_density)%. Using literals index: false.\n")
end


main()
