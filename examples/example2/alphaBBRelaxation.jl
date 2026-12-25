#=

alphaBBRelaxation.jl 

Using alphaBB relaxation
with new lower bounding method
for dynamic global optimization. 

For Example2.jl.

Written by Steven Chui on 2026-03-08
Updated by Steven Chui on 2026-12-06

References
------------------------------------
Adjiman, C. S., Dallwig, S., Floudas, C. A., & Neumaier, A. (1998). 
A global optimization method, αBB, 
for general twice-differentiable constrained NLPs—I. 
Theoretical advances. Computers & Chemical Engineering, 
22(9), 1137-1158.

=#

#=================================================#
# 1st variant in our paper
# Treating g as one nonlinear term
#=================================================#

H1(x,p) =

    [
        0     0     1;
        0     (-p[1]/2500)*cos(x[2]/50)   (-1/50)*sin(x[2]/50);
        1    (-1/50)*sin(x[2]/50)   0
    ]    


function compute_alpha_v1(
    prob::DynamicOptimProblem,
    H::Function,
    xL::Vector{Float64},
    xU::Vector{Float64}
    )
    
    nx, np = [prob.nx, prob.np]

    # Compute vector d
    d = vcat((xU - xL), (prob.pU - prob.pL))
    # d = ones(nx+np)
    
    # Compute interval matrix A
    xIntv = Interval.(xL, xU)
    pIntv = prob.pIntv
    A = H(xIntv, pIntv) # Interval matrix A

    # Compute alpha values
    alphaVec = Vector{Float64}(undef, nx + np)
    
    # # x1 only depends on linear term
 
    for i in 1:(nx + np)

        sumTerm = 0.0

        for j = 1:(nx + np)

            if j != i
                aij = max(abs(A[i,j].lo), abs(A[i,j].hi))
                sumTerm += aij*d[j]/d[i]
            end #if

        end #for j

        alphaVec[i] = max(0, -0.5*(A[i,i].lo - sumTerm))

    end #for i

    return alphaVec

end #function


function compute_gCV_alphaBB_v1(
    prob::DynamicOptimProblem,
    alphaVec::Vector{Float64},
    x::Vector{Float64},
    xL::Vector{Float64},
    xU::Vector{Float64},
    p::Vector{Float64},
    )

    sumTerm = 0.0

    for i = 1:prob.nx
        sumTerm += alphaVec[i]*(xL[i] - x[i])*(xU[i] - x[i])
    end

    for j = 1:prob.np
        sumTerm += alphaVec[j + prob.nx]*(prob.pL[j] - p[j])*(prob.pU[j] - p[j])
    end

    return prob.g(x,p) + sumTerm

end #function


function gCV_alphaBB_gradient_cv_v1(grad,alphaVec, x, xL, xU, p, pL, pU)

    grad .=
    [
        p[1] + alphaVec[1]*(2*x[1] - xL[1] - xU[1]),
        (-p[1]/50)*sin(x[2]/50) + 1 + alphaVec[2]*(2*x[2] - xL[2] - xU[2]),
    ]
    return

end #function


function gCV_alphaBB_gradient_lower_bound_v1(grad,alphaVec, x, xL, xU, p, pL, pU)

    grad .=
    [
        p[1] + alphaVec[1]*(2*x[1] - xL[1] - xU[1]),
        (-p[1]/50)*sin(x[2]/50) + 1 + alphaVec[2]*(2*x[2] - xL[2] - xU[2]),
        cos(x[2]/50) + x[1] + alphaVec[3]*(2*p[1] - pL[1] - pU[1])
    ]
    return

end #function


function JCV_alphaBB_v1(
    prob::DynamicOptimProblem,
    pVec::Vector{Float64};
    tol::Float64 = IPOPT_TOL,
    maxIters::Int64 = IPOPT_MAX_ITER,
    printLevel::Int64=0
    )

    nx, np = [prob.nx, prob.np]

    # Solves for Scott-Barton state bounds and relaxations at given "p"
    # xBIntv, _ = x_relax(prob, prob.pL)
    # xBIntv,_ = x_relax(prob, prob.pL)
    xBIntv, xRIntv = x_relax(prob, pVec)

    # Convert state bounds from Interval to Vector
    xL = inf.(xBIntv)
    xU = sup.(xBIntv)

    # Setup slapted functions for JuMP
    alphaVec = compute_alpha_v1(prob,H1,xL,xU)
    # @show alphaVec
    gCV_opt(y...) = compute_gCV_alphaBB_v1(prob,alphaVec,collect(y[1:2]),xL,xU,pVec)
    gCV_opt_grad(grad, y...) = gCV_alphaBB_gradient_cv_v1(grad,alphaVec, collect(y[1:2]), xL, xU, pVec, prob.pL, prob.pU)
    
    # Setting up optimization problem model in IPOPT
    model = Model(Ipopt.Optimizer)
    set_optimizer_attribute(model, "print_level", printLevel)


    # Based on (Song & Khan,2022, Table 6)
    set_optimizer_attribute(model, "tol", tol)
    set_optimizer_attribute(model, "max_iter", maxIters)
    set_optimizer_attribute(model, "mu_strategy", "adaptive")
    set_optimizer_attribute(model, "hessian_approximation", "limited-memory")

    @variable(model, xRIntv[i].lo <= x[i = 1:nx] <= xRIntv[i].hi)
    @operator(model, obj, nx, gCV_opt, gCV_opt_grad)
    @objective(model, Min, obj(x...))

    # @constraint(model, w_upper_1, w <= prob.pU[1]*x[1] + xL[1]*pVec[1] - prob.pU[1]*xL[1])
    # @constraint(model, w_upper_2, w <= prob.pL[1]*x[1] + xU[1]*pVec[1] - prob.pL[1]*xU[1])
    # Solve optimization problem
    JuMP.optimize!(model)

    # Debug: print termination status
    # status = termination_status(model)
    # println("JCV_alphaBB termination status: ", status)

    return value(x), objective_value(model)

end #function


function JL_alphaBB_v1(
    prob::DynamicOptimProblem;
    tol::Float64 = IPOPT_TOL,
    maxIters::Int64 = IPOPT_MAX_ITER,
    printLevel::Int64=0
    )

     nx, np = [prob.nx, prob.np]

    # Solves for Scott-Barton state bounds
    # Recall: state bounds are constant on interval P = [pL, pU]
    xBIntv, _ = x_relax(prob, prob.pL)

    # Convert state bounds from Interval to Vector
    xL = inf.(xBIntv)
    xU = sup.(xBIntv)

    # Setup slapted functions for JuMP
    alphaVec = compute_alpha_v1(prob,H1,xL,xU)
    # println("alpha values for full vars = ",alphaVec)
    gCV_opt(y...) = compute_gCV_alphaBB_v1(prob,alphaVec,collect(y[1:2]),xL,xU, collect(y[3:3]))
    gCV_opt_grad(grad, y...) = gCV_alphaBB_gradient_lower_bound_v1(grad,alphaVec, collect(y[1:2]), xL, xU, collect(y[3:3]), prob.pL, prob.pU)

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


    @variable(model, xL[i]<= x[i = 1:nx] <= xU[i])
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

    return pSol, objective_value(model)

end #function

#=================================================#
# 2nd variant in our paper
# Relaxing bilinear term as convex envelope
#=================================================#

"""
Hessian interval matrix of cost function 'g'
"""
H2(x,p) =

    [
        0.0     0.0     0;
        0.0     (-p[1]/2500)*cos(x[2]/50)   (-1/50)*sin(x[2]/50);
        0    (-1/50)*sin(x[2]/50)   0.0
    ]    


"""
Compute alpha based on Thm 3.13 in Adjiman et al (1998)
"""

function compute_alpha_v2(
    prob::DynamicOptimProblem,
    H::Function,
    xL::Vector{Float64},
    xU::Vector{Float64}
    )
    
    nx, np = [prob.nx, prob.np]

    # Compute vector d
    d = vcat((xU - xL), (prob.pU - prob.pL))
    # d = ones(nx+np)
    
    # Compute interval matrix A
    xIntv = Interval.(xL, xU)
    pIntv = prob.pIntv
    A = H(xIntv, pIntv) # Interval matrix A

    # Compute alpha values
    alphaVec = Vector{Float64}(undef, nx + np)
    
    # # x1 only depends on linear term
    alphaVec[1] = 0.0

    for i in 2:(nx + np)

        sumTerm = 0.0

        for j = 2:(nx + np)

            if j != i
                aij = max(abs(A[i,j].lo), abs(A[i,j].hi))
                sumTerm += aij*d[j]/d[i]
            end #if

        end #for j

        alphaVec[i] = max(0, -0.5*(A[i,i].lo - sumTerm))

    end #for i

    return alphaVec

end #function


function compute_gCV_alphaBB_v2(
    prob::DynamicOptimProblem,
    alphaVec::Vector{Float64},
    x::Vector{Float64},
    xL::Vector{Float64},
    xU::Vector{Float64},
    p::Vector{Float64},
    w::Float64
    )

    sumTerm = 0.0

    # x2
    sumTerm += alphaVec[2]*(xL[2] - x[2])*(xU[2] - x[2])

    # p
    sumTerm += alphaVec[3]*(prob.pL[1] - p[1])*(prob.pU[1] - p[1])

    return p[1]*cos(x[2]/50) + sumTerm + x[2] + w

end #function

#=================================================#
# Gradient functions
#=================================================#

function gCV_alphaBB_gradient_cv_v2(grad,alphaVec, x, xL, xU, p, pL, pU)

    grad .=
    [
        0,
        (-p[1]/50)*sin(x[2]/50) + 1 + alphaVec[2]*(2*x[2] - xL[2] - xU[2]),
        1
    ]
    return

end #function

function gCV_alphaBB_gradient_lower_bound_v2(grad,alphaVec, x, xL, xU, p, pL, pU)

    grad .=
    [
        0,
        (-p[1]/50)*sin(x[2]/50) + 1 + alphaVec[2]*(2*x[2] - xL[2] - xU[2]),
        cos(x[2]/50) + alphaVec[3]*(2*p[1] - pL[1] - pU[1]),
        1
    ]
    return

end #function

#=================================================#
# Convex relaxations and lower bound
#=================================================#

function JCV_alphaBB_v2(
    prob::DynamicOptimProblem,
    pVec::Vector{Float64};
    tol::Float64 = IPOPT_TOL,
    maxIters::Int64 = IPOPT_MAX_ITER,
    printLevel::Int64=0
    )

    nx, np = [prob.nx, prob.np]

    # Solves for Scott-Barton state bounds and relaxations at given "p"
    # xBIntv, _ = x_relax(prob, prob.pL)
    # xBIntv,_ = x_relax(prob, prob.pL)
    xBIntv, xRIntv = x_relax(prob, pVec)

    # Convert state bounds from Interval to Vector
    xL = inf.(xBIntv)
    xU = sup.(xBIntv)

    # Setup slapted functions for JuMP
    alphaVec = compute_alpha_v2(prob,H2,xL,xU)
    gCV_opt(y...) = compute_gCV_alphaBB_v2(prob,alphaVec,collect(y[1:2]),xL,xU,pVec, y[3])
    gCV_opt_grad(grad, y...) = gCV_alphaBB_gradient_cv_v2(grad,alphaVec, collect(y[1:2]), xL, xU, pVec, prob.pL, prob.pU)
    
    # Setting up optimization problem model in IPOPT
    model = Model(Ipopt.Optimizer)
    set_optimizer_attribute(model, "print_level", printLevel)


    # Based on (Song & Khan,2022, Table 6)
    set_optimizer_attribute(model, "tol", tol)
    set_optimizer_attribute(model, "max_iter", maxIters)
    set_optimizer_attribute(model, "mu_strategy", "adaptive")
    set_optimizer_attribute(model, "hessian_approximation", "limited-memory")

    @variable(model, xRIntv[i].lo <= x[i = 1:nx] <= xRIntv[i].hi)
    @variable(model, w)
    @operator(model, obj, nx + 1, gCV_opt, gCV_opt_grad)
    @objective(model, Min, obj(x..., w))
    @constraint(model, w_lower_1, w >= prob.pL[1]*x[1] + xL[1]*pVec[1] - prob.pL[1]*xL[1])
    @constraint(model, w_lower_2, w >= prob.pU[1]*x[1] + xU[1]*pVec[1] - prob.pU[1]*xU[1])
    # @constraint(model, w_upper_1, w <= prob.pU[1]*x[1] + xL[1]*pVec[1] - prob.pU[1]*xL[1])
    # @constraint(model, w_upper_2, w <= prob.pL[1]*x[1] + xU[1]*pVec[1] - prob.pL[1]*xU[1])
    # Solve optimization problem
    JuMP.optimize!(model)

    # Debug: print termination status
    # status = termination_status(model)
    # println("JCV_alphaBB termination status: ", status)

    return value(x), objective_value(model)

end #function


function JL_alphaBB_v2(
    prob::DynamicOptimProblem;
    tol::Float64 = IPOPT_TOL,
    maxIters::Int64 = IPOPT_MAX_ITER,
    printLevel::Int64=0
    )

     nx, np = [prob.nx, prob.np]

    # Solves for Scott-Barton state bounds
    # Recall: state bounds are constant on interval P = [pL, pU]
    xBIntv, _ = x_relax(prob, prob.pL)

    # Convert state bounds from Interval to Vector
    xL = inf.(xBIntv)
    xU = sup.(xBIntv)

    # Setup slapted functions for JuMP
    alphaVec = compute_alpha_v2(prob,H2,xL,xU)
    gCV_opt(y...) = compute_gCV_alphaBB_v2(prob,alphaVec,collect(y[1:2]),xL,xU, collect(y[3:3]), y[4])
    gCV_opt_grad(grad, y...) = gCV_alphaBB_gradient_lower_bound_v2(grad,alphaVec, collect(y[1:2]), xL, xU, collect(y[3:3]), prob.pL, prob.pU)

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


    # @variable(model, x[i = 1:nx])
    @variable(model, xL[i] <= x[i = 1:nx] <= xU[i])
    @variable(model, prob.pL[i] <= p[i = 1:np] <= prob.pU[i])
    @variable(model, indX[i = 1:nx] in Parameter(i))
    @variable(model, w)

    @operator(model, obj, (nx + np + 1), gCV_opt, gCV_opt_grad)
    @operator(model, xcv, (np + 1), xCV_opt, xCV_opt_grad)
    @operator(model, xcc, (np + 1), xCC_opt, xCC_opt_grad)

    @objective(model, Min, obj(x..., p..., w))
    @constraint(model, cv_constr[i=1:nx], xcv(p...,indX[i]) <= x[i])
    @constraint(model, cc_constr[i=1:nx], xcc(p...,indX[i]) >= x[i])
    @constraint(model, w_lower_1, w >= prob.pL[1]*x[1] + xL[1]*p[1] - prob.pL[1]*xL[1])
    @constraint(model, w_lower_2, w >= prob.pU[1]*x[1] + xU[1]*p[1] - prob.pU[1]*xU[1])

    # print(model)

    # Solve optimization problem
    JuMP.optimize!(model)

    if np == 1
        pSol = value(p)[1]
    else
        pSol = value(p)
    end #if

    return pSol, objective_value(model)

end #function