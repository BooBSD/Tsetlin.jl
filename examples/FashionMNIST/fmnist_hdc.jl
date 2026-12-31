include("../../src/Tsetlin.jl")

import Pkg
[Base.find_package(p) === nothing && Pkg.add(p) for p in ["MLDatasets"]]

using Dates
using Random
using Serialization
using Base.Threads
using MLDatasets: MNIST, FashionMNIST
using .Tsetlin: TMClassifier, InputVector, InputBatch, train!, unzip


# const DATASET = MNIST
const DATASET = FashionMNIST
const HV_PATH = joinpath(tempdir(), "hvectors_fmnist")
const DATASET_PATH = joinpath(tempdir(), "dataset_fmnist")
const HORIZONTAL_FLIP_AUGMENTATION = false
const DATASET_CACHING = false

const HV_TYPE = Float32
const HV_DIMENSIONS = 1024 * 32
const X = 28
const Y = 28
const PIXEL_SIMILARITY_WINDOW_SIZE = 3
const HV_POWER = 2.5

# const CLAUSES = 32
# const T = 512
# const S = 1024 * 32
# const L = 1024 * 16
# const LF = 1024 * 16

const CLAUSES = 128
const T = 1024
const S = 1024 * 32
const L = 1024 * 16
const LF = 1024 * 16

# const CLAUSES = 512
# const T = 2048
# const S = 1024 * 32
# const L = 1024 * 16
# const LF = 1024 * 16

const STATES_NUM = 256
const INCLUDE_LIMIT = 240
const EPOCHS = 1_000


function bundle!(
    acc::Memory{HV_TYPE},
    scratch::InputVector,
    image::Matrix{HV_TYPE},
    hvectors::Memory{Vector{HV_TYPE}},
)::InputVector
    BLOCK = 2048
    tmp = Memory{HV_TYPE}(undef, BLOCK)
    fill!(acc, zero(HV_TYPE))
    X, Y = size(image)
    @inbounds for offset in 0:BLOCK:HV_DIMENSIONS-1
        n = min(BLOCK, HV_DIMENSIONS - offset)
        for x in 1:X
            all(iszero, @view image[x, :]) && continue
            fill!(tmp, zero(HV_TYPE))
            for y in 1:Y
                weight = image[x, y]
                iszero(weight) && continue
                hv_y = hvectors[X + y]
                @simd for k in 1:n
                    tmp[k] += weight * hv_y[offset + k]
                end
            end
            hv_x = hvectors[x]
            @simd for k in 1:n
                acc[offset + k] += hv_x[offset + k] * tmp[k]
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


if DATASET_CACHING
    print("\nLoading cached dataset... ")
    hvectors = deserialize(HV_PATH)
    X_train, y_train, X_test, y_test = deserialize(DATASET_PATH)
    println("Done.")
else
    print("\nPreparing dataset... ")
    if HORIZONTAL_FLIP_AUGMENTATION
        X_train, y_train = DATASET(:train, Tx=HV_TYPE)[:]
        x_train = cat(X_train, reverse(X_train, dims=1), dims=3)
        x_train = [x_train[:, :, i] for i in 1:size(x_train)[3]]
        y_train = vcat(y_train, y_train)
    else
        x_train, y_train = unzip([DATASET(:train, Tx=HV_TYPE)...])
    end
    x_test, y_test = unzip([DATASET(:test, Tx=HV_TYPE)...])
    n_default = Threads.nthreads(:default)
    n_interact = Threads.nthreads(:interactive)
    prepare_time = @elapsed begin
        hvectors = Memory{Vector{HV_TYPE}}(undef, X + Y)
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
        serialize(HV_PATH, hvectors)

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


# Training the TM model
tm = TMClassifier(HV_DIMENSIONS, y_train, CLAUSES, T, S, L, LF, states_num=STATES_NUM, include_limit=INCLUDE_LIMIT)
train!(tm, X_train, y_train, X_test, y_test, EPOCHS)
