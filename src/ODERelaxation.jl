#=
ODERelaxation.jl

Functions for constructing ODE relaxations
using Scott & Barton's method

Written by Steven Chui
=#

using DifferentialEquations, SciMLSensitivity
using McCormick


# Defining constants
const DEFAULT_EPSILON = 1e-10    # epsilon for handing relaxation overlapping
const ODE_ABS_TOL = 1e-8
const ODE_REL_TOL = 1e-7

# Helper function
function vector_to_interval(Vec::Vector{Float64})
    n = Int(length(Vec)/2)
    Intv = Vector{Interval{Float64}}(undef,n)
    for i = 1:n
        Intv[i] = Interval(Vec[2*i-1], Vec[2*i])
    end #for
    return Intv
end #function


# Helper function
function create_McCormick_object(
    prob::DynamicOptimProblem,
    xRIntv::Vector{Interval{Float64}},
    xBIntv::Vector{Interval{Float64}},
    pVec::Vector{Float64})

    n = max(prob.nx,prob.np)
    xMC = [MC{n,NS}(xRIntv[i].lo, xRIntv[i].hi, xBIntv[i]) for i = 1:prob.nx]
    pMC = [MC{n,NS}(pVec[j], pVec[j], prob.pIntv[j]) for j = 1:prob.np]
    return xMC, pMC
end #function


# Solve ODE system by RK4 method, adaptive timestep
function solve_ODE(
    ODE_RHS::Function,
    x0::Vector{Float64},
    param,
    tSpan::Tuple{Float64, Float64})

    prob = ODEProblem(ODE_RHS, x0, tSpan, param)
    sol = solve(prob, BS3(), abstol = ODE_ABS_TOL, reltol = ODE_REL_TOL)
    return sol ## --> Function

end #function


#--------------------------------------------------------------------------------------#
# Harrison state bounds and Scott-Barton ODE relaxations
#--------------------------------------------------------------------------------------#

# Generate initial conditions for Harrison bounds & Scott-Barton ODE relaxations
function state_initial_cond(
    prob::DynamicOptimProblem,
    pVec::Vector{Float64};
    epsilon::Float64=DEFAULT_EPSILON)

    xR0 = Vector{Float64}(undef, 2*prob.nx) # Inital conditons for S&B ODE relaxations
    xB0 = Vector{Float64}(undef, 2*prob.nx) # Initial conditions for Harrison bounds

    # Compute std McCormick relaxations of x0 on P, evaluate at pVal
    pMC = [MC{prob.np,NS}(pVec[i], prob.pIntv[i], i) for i = 1:prob.np]
    x0MC = x0(pMC)

    for i in 1:prob.nx # each x[i]
        CV0 = x0MC[i].cv
        CC0 = x0MC[i].cc
        xIntv = x0MC[i].Intv

        xCV = max(xIntv.lo, CV0)
        xCC = min(xIntv.hi, CC0)
        xB0[2*i-1] = xIntv.lo - 2*epsilon
        xB0[2*i] = xIntv.hi + 2*epsilon
        xR0[2*i-1] = xCV - epsilon
        xR0[2*i] = xCC + epsilon
    end #for

    initialCond = vcat(xB0, xR0)
    return initialCond  # -> Vector{Float64}
end #function


# For np = 1; for convex sampling purpose
function state_initial_cond(
    prob::DynamicOptimProblem,
    pVal::Float64;
    epsilon::Float64=DEFAULT_EPSILON)

    initialCond = state_initial_cond(prob, [pVal]; epsilon)
    return initialCond
end #function


# ODE system for Harrison state bounds (Harrison, 1976)
function state_bound_RHS(
    prob::DynamicOptimProblem,
    xBVec::Vector{Float64},
    t)

    xBIntv = vector_to_interval(xBVec)
    dxBdt = Vector{Float64}(undef,2*prob.nx)

     for (i,intv) in enumerate(xBIntv)
        lowerFlat = deepcopy(xBIntv)
        upperFlat = deepcopy(xBIntv)
        lowerFlat[i] = Interval(intv.lo, intv.lo)
        upperFlat[i] = Interval(intv.hi, intv.hi)

        dxLdt = prob.ODE_RHS(lowerFlat,prob.pIntv,t)[i].lo
        dxUdt = prob.ODE_RHS(upperFlat,prob.pIntv,t)[i].hi
        dxBdt[2*i-1] = dxLdt
        dxBdt[2*i] = dxUdt
    end #for xB

    return dxBdt  # -> Vector{Float64}
end #function


# ODE system for Scott-Barton ODE relaxations (eq 33, Scott-Barton, 2013)
function state_relax_RHS(
    prob::DynamicOptimProblem,
    xIC::Vector{Float64},
    pVec::Vector{Float64},
    t)

    # Input extractions
    xBVec = xIC[1:2*prob.nx]
    xRVec = xIC[2*prob.nx+1:end]
    
    dBdtVec = state_bound_RHS(prob, xBVec, t)    # Harrison bounds
    dBdtIntv = vector_to_interval(dBdtVec)
    dRdtVec = Vector{Float64}(undef, 2*prob.nx)

    # convert vector to Interval
    xBIntv = vector_to_interval(xBVec)
    xRIntv = vector_to_interval(xRVec)

    for (i,intv) in enumerate(xRIntv)
        # Allocate variable names
        xCV = xRIntv[i].lo
        xCC = xRIntv[i].hi
        xL = xBIntv[i].lo
        xU = xBIntv[i].hi

        # Flattening
        cvFlat = deepcopy(xRIntv)
        ccFlat = deepcopy(xRIntv)
        cvFlat[i] = Interval(intv.lo, intv.lo)
        ccFlat[i] = Interval(intv.hi, intv.hi)

        # Convex relaxations
        # xMC, pMC = create_McCormick_object(cvFlat, xBIntv, pVec, prob.pIntv, prob.nx, prob.np)
        xMC, pMC = create_McCormick_object(prob, cvFlat, xBIntv, pVec)
        u = prob.ODE_RHS(xMC, pMC, t)[i].cv
        if xCV > xL 
            dxCV = u
        else ## xCV <= xL
            dxCV = max(dBdtIntv[i].lo, u)
        end

        # Concave relaxations
        # xMC, pMC = create_McCormick_object(ccFlat, xBIntv, pVec, prob.pIntv, prob.nx, prob.np)
        xMC, pMC = create_McCormick_object(prob, ccFlat, xBIntv, pVec)
        o = prob.ODE_RHS(xMC, pMC, t)[i].cc
        if xCC < xU 
            dxCC = o
        else    ## xCC >= xU
            dxCC = min(dBdtIntv[i].hi, o)
        end

        dRdtVec[2*i-1] = dxCV
        dRdtVec[2*i] = dxCC

    end #for
    deriv = vcat(dBdtVec, dRdtVec)
    return deriv
end #function


# For np = 1; input p::Float64
function state_relax_RHS(
    prob::DynamicOptimProblem,
    xIC::Vector{Float64},
    pVal::Float64,
    t)

    deriv = state_relax_RHS(prob, xIC, [pVal], t)
    return deriv

end #function


# Computes Harrison state bounds & Scott-Barton x^{cv/cc} at a given pVec
function x_relax(
    prob::DynamicOptimProblem,
    pVec::Vector{Float64};
    tVal::Float64 = prob.tSpan[end])

    xR0 = state_initial_cond(prob, pVec)
    f = (x,p,t) -> state_relax_RHS(prob,x,p,t)
    sol = solve_ODE(f, xR0, pVec, prob.tSpan)
    xAll = sol(tVal)
    xB = vector_to_interval(xAll[1:2*prob.nx])
    xR = vector_to_interval(xAll[2*prob.nx+1:end])
    return xB, xR  ## Vector{Interval{Float64}}
end #function


# For np = 1; input p::Float64
function x_relax(
    prob::DynamicOptimProblem,
    pVal::Float64;
    tVal::Float64 = prob.tSpan[end])

    xB,xR = x_relax(prob, [pVal]; tVal)
    return xB,xR
end #function



function x_sensitivity(prob::DynamicOptimProblem, pVec::Vector{Float64})

    # define an in-place ODE, required for sensitivity problem
    function f(dx,x,p,t) 
        dx .= prob.ODE_RHS(x,p,t)
    end


    ODEprob = ODEForwardSensitivityProblem(f, prob.x0(pVec), prob.tSpan, pVec)
    sol = DifferentialEquations.solve(ODEprob, BS3(), abstol = ODE_ABS_TOL, reltol=ODE_REL_TOL)
    x,dxdp = extract_local_sensitivities(sol, prob.tSpan[end])
    S = hcat(dxdp...)
    return x, S
end #function

#============================================================#
# Convex and concave state relaxations (for EAGO)
#============================================================#


function xCV(prob::DynamicOptimProblem, pVec::Vector{Float64}, i::Int64)

    _, xRIntv = x_relax(prob, pVec)
    return xRIntv[i].lo

end #function


function xCC(prob::DynamicOptimProblem, pVec::Vector{Float64}, i::Int64)

    _, xRIntv = x_relax(prob, pVec)
    return xRIntv[i].hi
    
end #function


function xCV_grad(grad, prob::DynamicOptimProblem, pVec::Vector{Float64}, i::Int64)

    _, xcvgrad = compute_GMBcv_subgradients(pVec, prob.pL, prob.pU, i)
    grad[1:prob.np] = xcvgrad

    return

end # function


function xCC_grad(grad, prob::DynamicOptimProblem, pVec::Vector{Float64}, i::Int64)

    _,xccgrad = compute_GMBcc_subgradients(pVec, prob.pL, prob.pU, i)
    grad[1:prob.np] = xccgrad

    return 

end #function


# # format of y: [p1, p2, p3, ..., i]
# xCV_opt(y...) = xCV(prob, collect(y[1:end-1]), Int(y[end]))
# xCC_opt(y...) = xCC(prob, collect(y[1:end-1]), Int(y[end]))

# xCV_opt_grad(grad, y...) = xCV_grad(grad, prob, collect(y[1:end-1]), Int(y[end]))
# xCC_opt_grad(grad, y...) = xCC_grad(grad, prob, collect(y[1:end-1]), Int(y[end]))