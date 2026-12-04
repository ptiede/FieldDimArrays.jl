module FieldDimArraysAbstractFFTsExt

using AbstractFFTs: AbstractFFTs, Plan
using FieldDimArrays: FieldDimArray, _rewrap

# A plan for a `FieldDimArray` holds a plan for its parent and transforms every component.
# Being its own type keeps `*` unambiguous with plan types that define `*(plan, ::AbstractArray)`.
struct FieldPlan{T, P <: Plan{T}} <: Plan{T}
    plan::P
end

for f in (:plan_fft, :plan_bfft, :plan_ifft, :plan_fft!, :plan_bfft!, :plan_ifft!)
    @eval function AbstractFFTs.$f(a::FieldDimArray, region; kws...)
        _checkregion(a, region)
        return FieldPlan(AbstractFFTs.$f(parent(a), region; kws...))
    end
end

function _checkregion(a::FieldDimArray, region)
    issubset(region, 1:ndims(a)) ||
        throw(ArgumentError("region $region is not within the $(ndims(a)) dims of the FieldDimArray"))
    return nothing
end

Base.:*(p::FieldPlan, a::FieldDimArray) = _rewrap(a, p.plan * parent(a))
Base.inv(p::FieldPlan) = FieldPlan(inv(p.plan))
Base.adjoint(p::FieldPlan) = FieldPlan(adjoint(p.plan))

end
