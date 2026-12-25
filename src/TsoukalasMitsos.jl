#=

TsoukalasMitsos.jl

Applying Tsoukalas-Mitsos relaxation rule 
for lower bounding in dynamic optimization problems

Written by Steven Chui on 2026-01-13
Updated by Steven Chui on 2026-12-05

=#

using McCormick, DifferentialEquations
using JuMP, Ipopt, EAGO
using DelimitedFiles
import MathOptInterface as MOI

include("DynamicOptimProblem.jl")
include("ODERelaxation.jl")
# include("generate_relaxation_data.jl")
# include("plot_relaxation_data.jl")



# Objective function J(p)
function J_func(prob::DynamicOptimProblem, pVec::Vector{Float64})

    xSol = solve_ODE(prob.ODE_RHS, prob.x0(pVec), pVec, prob.tSpan)
    xVec = xSol(prob.tSpan[end])
    JVal = prob.g(xVec, pVec)
    return JVal

end # function



function JMC(prob::DynamicOptimProblem, pVec::Vector{Float64})

    xB, xR = x_relax(prob, pVec)
    nx, np = [prob.nx, prob.np]
    nMC = nx + np

    xMC = [MC{nMC,NS}(xR[i].lo, xR[i].hi, xB[i]) for i = 1:prob.nx]
    pMC = [MC{nMC,NS}(pVec[i], pVec[i], prob.pIntv[i]) for i = 1:prob.np]
    JMC = prob.g(xMC, pMC)
    return JMC

end #function

function JCV_GMB(prob::DynamicOptimProblem, p::Float64)
    return JMC(prob, [p]).cv
end  #function


function JL_IAB(prob::DynamicOptimProblem)
    return JMC(prob, prob.pL).Intv.lo
end #function


#==========================================================#
# Setting up tolerances
# FYI: ODE solver: BS3(), relative tolerance = 1e-8
#==========================================================#

const IPOPT_TOL = 1e-5
const IPOPT_MAX_ITER = 20
const EAGO_TOL = 1e-4



# A function that generates subgradient static vector
# of length N, with element 1.0 at i^th index.
function grad_vec(N,i)
    grad = @SVector zeros(N)
    grad = setindex(grad, 1.0, i)
    return grad
end #function

#============================================================#
# Convex relaxation of J by Tsoukalas-Mitsos's rule
#============================================================#

function gCV(prob::DynamicOptimProblem, xVec, xBVec, pVec)

    np, nx = [prob.np, prob.nx]

    # Construct McCormick relaxation
    nMC = np + nx
    xMC = [MC{nMC,NS}(xVec[i], xVec[i], Interval(xBVec[2*i-1], xBVec[2*i]), grad_vec(nMC,i), grad_vec(nMC,i), false) for i = 1:nx]
    pMC = [MC{nMC,NS}(pVec[i], pVec[i], prob.pIntv[i], grad_vec(nMC,i+nx), grad_vec(nMC,i+nx), false) for i = 1:np]
    return prob.g(xMC, pMC).cv
    
end #function


function gCV_grad(grad, prob::DynamicOptimProblem, xVec, xBVec, pVec)

    np, nx = [prob.np, prob.nx]

    # Construct McCormick relaxation
    nMC = np + nx
    xMC = [MC{nMC,NS}(xVec[i], xVec[i], Interval(xBVec[2*i-1], xBVec[2*i]), grad_vec(nMC,i), grad_vec(nMC,i), false) for i = 1:nx]
    pMC = [MC{nMC,NS}(pVec[i], pVec[i], prob.pIntv[i], grad_vec(nMC,i+nx), grad_vec(nMC,i+nx), false) for i = 1:np]

    # @show prob.g(xMC, pMC).cv_grad
    grad .= prob.g(xMC, pMC).cv_grad[1:nx]
    return
    
end #function


function JCV_M(
    prob::DynamicOptimProblem,
    pVec::Vector{Float64};
    tol = IPOPT_TOL,
    maxIters = IPOPT_MAX_ITER
    )

    nx, np = [prob.nx, prob.np]

    # Solves for Scott-Barton state bounds and relaxations at given "p"
    xBIntv, xRIntv = x_relax(prob, pVec)

    # Convert state bounds from Interval to Vector
    xBVec = Vector{Float64}(undef, 2*nx)
    for i in 1:nx
        xBVec[2*i - 1] = xBIntv[i].lo
        xBVec[2*i] = xBIntv[i].hi
    end #for

    # Setup functions for JuMP
    gCV_opt(x...) = gCV(prob, collect(x), xBVec, pVec)
    gCV_opt_grad(grad, x...) = gCV_grad(grad, prob, collect(x), xBVec, pVec)
    
    # gCV_opt_grad(grad, [1.0, 1.0]...)
    # @show grad
    # Setup optimization problem
    # format of object passing into gCV() and gCV_grad()
    # [pVec, xVec, xBVec]
    # e.g: [p, x1, x2, x1L, x1U, x2L, x2U]

    model = Model(Ipopt.Optimizer)
    set_optimizer_attribute(model, "print_level", 0)


    # Based on (Song & Khan,2022, Table 6)
    set_optimizer_attribute(model, "tol", tol)
    set_optimizer_attribute(model, "max_iter", maxIters)
    set_optimizer_attribute(model, "mu_strategy", "adaptive")
    set_optimizer_attribute(model, "hessian_approximation", "limited-memory")

    @variable(model, xRIntv[i].lo <= x[i = 1:nx] <= xRIntv[i].hi)
    @operator(model, obj, nx, gCV_opt, gCV_opt_grad)
    @objective(model, Min, obj(x...))
    
    # Solve optimization problem
    JuMP.optimize!(model)

    # Debug: print termination status
    status = termination_status(model)
    # println("JCV_TM termination status: ", status)

    return value(x), objective_value(model)

end #function


function gCV_grad_lower_bound(grad, prob::DynamicOptimProblem, xVec, xBVec, pVec)

    np, nx = [prob.np, prob.nx]

    # Construct McCormick relaxation
    nMC = np + nx
    xMC = [MC{nMC,NS}(xVec[i], xVec[i], Interval(xBVec[2*i-1], xBVec[2*i]), grad_vec(nMC,i), grad_vec(nMC,i), false) for i = 1:nx]
    pMC = [MC{nMC,NS}(pVec[i], pVec[i], prob.pIntv[i], grad_vec(nMC,i+nx), grad_vec(nMC,i+nx), false) for i = 1:np]
    grad .= prob.g(xMC, pMC).cv_grad

    return
    
end #function


#============================================================#
# New lower bound
#============================================================#

function JL_M(
    prob::DynamicOptimProblem; 
    tol::Float64=IPOPT_TOL, 
    maxIters::Int64=IPOPT_MAX_ITER,
    printLevel::Int64=0
    )


    # println("In JL_TM")
    nx, np = [prob.nx, prob.np]

    # Solves for Scott-Barton state bounds
    # Recall: state bounds are constant on interval P = [pL, pU]
    xBIntv, _ = x_relax(prob, prob.pL)

    # Convert state bounds from Interval to Vector
    xBVec = Vector{Float64}(undef, 2*nx)
    for i in 1:nx
        xBVec[2*i - 1] = xBIntv[i].lo
        xBVec[2*i] = xBIntv[i].hi
    end #for

    # Setup function wrapper for splatting
    # format of y: [x1 x2, p1]
    gCV_opt(y...) = gCV(prob, collect(y[1:nx]), xBVec, collect(y[nx+1:end]))
    gCV_opt_grad(grad, y...) = gCV_grad_lower_bound(grad, prob, collect(y[1:nx]), xBVec, collect(y[nx+1:end]))

    # format of y: [p1, i]
    xCV_opt(y...) = xCV(prob, collect(y[1:np]), Int(y[end]))
    xCC_opt(y...) = xCC(prob, collect(y[1:np]), Int(y[end]))

    xCV_opt_grad(grad, y...) = xCV_grad(grad, prob, collect(y[1:np]), Int(y[end]))
    xCC_opt_grad(grad, y...) = xCC_grad(grad, prob, collect(y[1:np]), Int(y[end]))



    model = Model(Ipopt.Optimizer)
    set_optimizer_attribute(model, "print_level", printLevel)

    # Based on (Song & Khan,2022, Table 6)
    set_optimizer_attribute(model, "tol", tol)
    set_optimizer_attribute(model, "max_iter", maxIters)
    set_optimizer_attribute(model, "mu_strategy", "adaptive")
    set_optimizer_attribute(model, "hessian_approximation", "limited-memory")

    @variable(model, xBIntv[i].lo <= x[i = 1:nx] <= xBIntv[i].hi)
    @variable(model, prob.pL[i] <= p[i = 1:np] <= prob.pU[i])
    @variable(model, indX[i = 1:nx] in Parameter(i))

    @operator(model, obj, (nx + np), gCV_opt, gCV_opt_grad)
    @operator(model, xcv, (np + 1), xCV_opt, xCV_opt_grad)
    @operator(model, xcc, (np + 1), xCC_opt, xCC_opt_grad)


    @objective(model, Min, obj(x..., p...))
    @constraint(model, cv_constr[i=1:nx], xcv(p...,indX[i]) <= x[i])
    @constraint(model, cc_constr[i=1:nx], xcc(p...,indX[i]) >= x[i])

    # print(model)

    # Solve optimization problem
    JuMP.optimize!(model)

    if np == 1
        pSol = value(p)[1]
    else
        pSol = value(p)
    end #if

    # println("JL_TM optimal p = ", value(p))
    # println("JL_TM optimal value = ", objective_value(model))
    # println("JL_TM lower bound iter = ", barrier_iterations(model))
    # println("JL_TM termination status = ", termination_status(model))

    return pSol, objective_value(model)

end #function


#============================================================#
# Generalized-McCormick-relaxation-based lower bound
#============================================================#

function JCV_GMB_subgradient(prob::DynamicOptimProblem, pVec::Vector{Float64})

    xB, xR = x_relax(prob, pVec)
    nx, np = [prob.nx, prob.np]
    nMC = nx + np

    # subgradient propagation
    # format [x1, x2, p]

    xMC = Vector{MC}(undef,nx)

    for i in 1:nx

        xicvGrad = compute_GMBcv_subgradients(pVec, prob.pL, prob.pU, i)[2]
        xiccGrad = compute_GMBcc_subgradients(pVec, prob.pL, prob.pU, i)[2]
        # @show xicvGrad
        # @show xiccGrad

        cvGradVec = @SVector zeros(nMC)
        ccGradVec = @SVector zeros(nMC)

        for k = 1:np
            cvGradVec = setindex(cvGradVec, xicvGrad[k], k+nx)
            ccGradVec = setindex(ccGradVec, xiccGrad[k], k+nx)
        end

        xMC[i] = MC{nMC,NS}(xR[i].lo, xR[i].hi, xB[i], cvGradVec, ccGradVec, false)
    end #for

    # xMC = [MC{nMC,NS}(xR[i].lo, xR[i].hi, xB[i]) for i = 1:prob.nx]
    pMC = [MC{nMC,NS}(pVec[i], pVec[i], prob.pIntv[i], grad_vec(nMC,i+nx), grad_vec(nMC,i+nx), false) for i = 1:prob.np]

    return prob.g(xMC, pMC).cv_grad

end #function


# Designed for np == 1
function JL_GMB(
    prob::DynamicOptimProblem;
    tol::Float64=IPOPT_TOL,
    maxIters::Int64=IPOPT_MAX_ITER,
    printLevel::Int64=0
    )
    
    JCV(p) = JMC(prob, [p]).cv
    JCV_grad(p) = JCV_GMB_subgradient(prob, [p])[prob.nx+1]


    model = Model(Ipopt.Optimizer)
    set_optimizer_attribute(model, "print_level", printLevel)

    # Based on (Song & Khan,2022, Table 6)
    set_optimizer_attribute(model, "tol", tol)
    set_optimizer_attribute(model, "max_iter", maxIters)
    set_optimizer_attribute(model, "mu_strategy", "adaptive")
    set_optimizer_attribute(model, "hessian_approximation", "limited-memory")

    @variable(model, prob.pL[1] <= p <= prob.pU[1])
    @operator(model, obj, 1, JCV, JCV_grad)
    @objective(model, Min, obj(p))

    JuMP.optimize!(model)

    return value(p), objective_value(model)

end #function

include("GlobalBB.jl")
include("PlottingTools.jl")

