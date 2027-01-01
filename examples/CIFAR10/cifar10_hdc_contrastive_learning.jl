include("../../src/Tsetlin.jl")

import Pkg
[Base.find_package(p) === nothing && Pkg.add(p) for p in ["MLDatasets"]]

using Dates
using Random
using Serialization
using Base.Threads
using Printf: @printf
using MLDatasets: CIFAR10
using .Tsetlin: TMClassifier, InputVector, InputBatch, train!, unzip, vote, accuracy, literals_sum


const HV_PATH = joinpath(tempdir(), "hvectors_cifar")
const DATASET_PATH = joinpath(tempdir(), "dataset_cifar")
const HV_TYPE = Float32
const HV_DIMENSIONS = 1024 * 128
const RANDOM_NEGATIVE_SAMPLE = false
const HORIZONTAL_FLIP_AUGMENTATION = false
const DATASET_CACHING = false

const X = 32
const Y = 32
const CHANNELS = 3
const PIXEL_SIMILARITY_WINDOW_SIZE = 4
const HV_POWER = 2.5

# const CLAUSES = 64
# const T = 1024 * 2
# const S = 1024 * 128
# const L = 1024 * 64
# const LF = 1024 * 64

const CLAUSES = 256
const T = 1024 * 4
const S = 1024 * 128
const L = 1024 * 64
const LF = 1024 * 64

# const CLAUSES = 1024
# const T = 1024 * 8
# const S = 1024 * 128
# const L = 1024 * 64
# const LF = 1024 * 64

const STATES_NUM = 256
const INCLUDE_LIMIT = 240
const EPOCHS = 1000


function bundle!(
    acc::Memory{HV_TYPE},
    scratch::InputVector,
    image::Array{HV_TYPE, 3},
    hvectors::Memory{Memory{HV_TYPE}},
)::InputVector
    BLOCK = 1024
    tmp_r = Memory{HV_TYPE}(undef, BLOCK)
    tmp_g = Memory{HV_TYPE}(undef, BLOCK)
    tmp_b = Memory{HV_TYPE}(undef, BLOCK)
    fill!(acc, zero(HV_TYPE))
    X, Y, C = size(image)
    C == 3 || throw(DimensionMismatch("3 channels are expected"))
    @inbounds for offset in 0:BLOCK:HV_DIMENSIONS-1
        n = min(BLOCK, HV_DIMENSIONS - offset)
        for x in 1:X
            fill!(tmp_r, zero(HV_TYPE))
            fill!(tmp_g, zero(HV_TYPE))
            fill!(tmp_b, zero(HV_TYPE))
            for y in 1:Y
                r, g, b = image[x, y, 1], image[x, y, 2], image[x, y, 3]
                iszero(r) && iszero(g) && iszero(b) && continue
                hv_y = hvectors[X + y]
                @simd ivdep for k in 1:n
                    h = hv_y[offset + k]
                    tmp_r[k] = muladd(r, h, tmp_r[k])
                    tmp_g[k] = muladd(g, h, tmp_g[k])
                    tmp_b[k] = muladd(b, h, tmp_b[k])
                end
            end
            hv_x = hvectors[x]
            hv_r = hvectors[X + Y + 1]
            hv_g = hvectors[X + Y + 2]
            hv_b = hvectors[X + Y + 3]
            @simd for k in 1:n
                i = offset + k
                acc[i] += hv_x[i] * (hv_r[i] * tmp_r[k] + hv_g[i] * tmp_g[k] + hv_b[i] * tmp_b[k])
            end
        end
    end
    @inbounds for c in eachindex(scratch)
        chunk = zero(UInt64)
        base = c * 64 - 63
        @simd for j in 0:63
            chunk |= (UInt64(acc[base + j] > zero(HV_TYPE)) << j)
        end
        scratch[c] = chunk
    end
    return scratch
end


function pixel_hypervectors(D, n; window=3)
    x = rand(D, n + window - 1) .* 2 .- 1
    p = rand(D, n + window - 1)
    H = Matrix{HV_TYPE}(undef, D, n)
    @inbounds for t in 1:n, d in 1:D
        best = t
        for k in t+1:t+window-1
            p[d, k] > p[d, best] && (best = k)
        end
        H[d, t] = x[d, best]
    end
    return H
end


@inline function mix_target!(result::InputVector, x::AbstractVector{UInt64}, target::InputVector)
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
        X_train, y_train = CIFAR10(:train, Tx=HV_TYPE)[:]
        x_train = cat(X_train, reverse(X_train, dims=1), dims=4)
        x_train = [x_train[:, :, :, i] for i in 1:size(x_train)[4]]
        y_train = vcat(y_train, y_train)
    else
        x_train, y_train = unzip([CIFAR10(:train, Tx=HV_TYPE)...])
    end
    x_test, y_test = unzip([CIFAR10(:test, Tx=HV_TYPE)...])

    n_default = Threads.nthreads(:default)
    n_interact = Threads.nthreads(:interactive)
    prepare_time = @elapsed begin
        targets_length = length(unique(y_train))
        hv_targets = Dict{Int, InputVector}()
        for y in unique(y_train)
            hv_targets[y] = InputVector(bitrand(HV_DIMENSIONS), copy=false)
        end
        serialize(HV_PATH, hv_targets)

        hvectors = Memory{Memory{HV_TYPE}}(undef, X + Y + CHANNELS)
        hvs = pixel_hypervectors(HV_DIMENSIONS, X, window=PIXEL_SIMILARITY_WINDOW_SIZE)
        for i in 1:X
            v = hvs[:, i]
            hvectors[i] = copysign.(abs.(v) .^ -HV_POWER, v)
        end
        hvs = pixel_hypervectors(HV_DIMENSIONS, Y, window=PIXEL_SIMILARITY_WINDOW_SIZE)
        for i in 1:Y
            v = hvs[:, i]
            hvectors[X + i] = copysign.(abs.(v) .^ -HV_POWER, v)
        end
        hvs = pixel_hypervectors(HV_DIMENSIONS, CHANNELS, window=1)
        for i in 1:CHANNELS
            v = hvs[:, i]
            hvectors[Y + Y + i] = v
        end

        X_train = InputBatch(HV_DIMENSIONS, length(x_train))
        X_test = InputBatch(HV_DIMENSIONS, length(x_test))
        accs = [Memory{HV_TYPE}(undef, HV_DIMENSIONS) for _ in 1:n_default]
        scratchs = [InputVector(HV_DIMENSIONS) for _ in 1:n_default]
        @threads for i in eachindex(x_train)
            tid = Threads.threadid() - n_interact
            hv = bundle!(accs[tid], scratchs[tid], x_train[i], hvectors)
            copyto!(view(X_train, :, i), hv)
        end
        @threads for i in eachindex(x_test)
            tid = Threads.threadid() - n_interact
            hv = bundle!(accs[tid], scratchs[tid], x_test[i], hvectors)
            copyto!(view(X_test, :, i), hv)
        end
    end
    serialize(DATASET_PATH, (X_train, y_train, X_test, y_test))
    println("Done. Elapsed in $(Time(0) + Second(round(Int, prepare_time))).")
end


function main()
    x_sample = InputVector(HV_DIMENSIONS)
    mix_target!(x_sample, view(X_train, :, 1), first(values(hv_targets)))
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
                    x = view(X_train, :, i)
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
                                mix_target!(res, x, hv_targets[cls])
                                train!(tm, res, false)
                            end
                        end
                    end
                end
            end
            testing_time = @elapsed begin
                len = length(y_test)
                predicted::Memory{Int} = Memory{Int}(undef, len)
                @threads for i in 1:len
                    x = view(X_test, :, i)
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
    println("Input vector size: $(HV_DIMENSIONS) bits, density: $(density)%, training dataset size: $(length(y_train)), testing dataset size: $(length(y_test)).")
    println("Average clause literal density: $(average_clause_density)%. Using literals index: false.\n")
end


main()
