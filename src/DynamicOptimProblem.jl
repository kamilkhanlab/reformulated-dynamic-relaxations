#=
DynamicOptimProblem.jl

Struct for setting up a dynamic optimization problem

Written by Steven Chui
=#


struct DynamicOptimProblem{T}
    g::Function
    dgdx::Function
    dgdp::Function
    ODE_RHS::Function
    x0::Function
    tSpan::Tuple{Float64,Float64}
    pL::T
    pU::T
    pIntv
    nx::Int64
    np::Int64
end

"""
    setup_dyn_optim_problem(
    g::Function,
    ODE_RHS::Function,
    x0::Function,
    tSpan::Tuple{Float64,Float64},
    pL,
    pU,
    )

Construct DynamicOptimProblem object.

"""
function setup_dyn_optim_problem(
    g::Function,
    dgdx::Function,
    dgdp::Function,
    ODE_RHS::Function,
    x0::Function,
    tSpan::Tuple{Float64,Float64},
    pL,
    pU,
    )

    np = Int(length(pL))
    nx = Int(length(x0(zeros(np,1))))
    pIntv = Interval.(pL,pU)

    # Pack pL, pU, pIntv as vectors if np = 1
    if (pL isa Float64 && pU isa Float64 && pIntv isa Interval{Float64})
        pL = [pL]
        pU = [pU]
        pIntv = [pIntv]
    end #if
    return DynamicOptimProblem(g, dgdx, dgdp, ODE_RHS, x0, tSpan, pL, pU, pIntv, nx, np)

end # function
