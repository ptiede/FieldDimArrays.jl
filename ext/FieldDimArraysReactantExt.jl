module FieldDimArraysReactantExt

using Reactant: Reactant, AnyTracedRArray
using Reactant.TracedRArrayOverrides: AbstractReactantArrayStyle
using FieldDimArrays: FieldDimArrays, FieldDimArray, FieldDimArrayStyle, _withcomponents, _rewrap,
    fieldview, fromcomponents, ncomponents

FieldDimArrays.componentwise(::AnyTracedRArray) = true

# A traced parent cannot be read one element at a time, so a sum reduces each component's
# slab, adding components separately.
Base.sum(a::FieldDimArray{T, N, <:AnyTracedRArray}; dims = :) where {T, N} = _tracedsum(a, dims)

function _tracedsum(a::FieldDimArray{T}, ::Colon) where {T}
    return fromcomponents(T, ntuple(k -> sum(fieldview(a, k)), Val(ncomponents(T))))
end
_tracedsum(a::FieldDimArray{T, N}, dims) where {T, N} = _rewrap(a, sum(parent(a); dims = filter(<=(N), Tuple(dims))))

function Base.BroadcastStyle(::FieldDimArrayStyle{N}, ::AbstractReactantArrayStyle{M}) where {N, M}
    return FieldDimArrayStyle{max(N, M)}()
end

# The element type of a traced `FieldDimArray` follows the element type of its traced parent.
Base.@nospecializeinfer function Reactant.traced_type_inner(
        @nospecialize(V::Type{<:FieldDimArray}),
        seen,
        mode::Reactant.TraceMode,
        @nospecialize(track_numbers::Type),
        @nospecialize(ndevices),
        @nospecialize(runtime)
    )
    V isa DataType || return V
    T, N, A = V.parameters
    A2 = Reactant.traced_type_inner(A, seen, mode, track_numbers, ndevices, runtime)
    return FieldDimArray{_withcomponents(T, eltype(A2)), N, A2}
end

end
