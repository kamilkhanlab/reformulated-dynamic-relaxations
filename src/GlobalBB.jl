#=

GlobalBB.jl

Customized structs and lower bounding routines
for dynamic global optimization using EAGO.jl.

All functions are designed to handle univariate "p".

Written by Steven Chui on 2026-12-05

=#


#===========================================================#
# EAGO custom extension
#===========================================================#


struct LowerBoundExt <: EAGO.ExtensionType 
    prob::DynamicOptimProblem
    lower_bound_func::Function
end


#===========================================================#
# EAGO functions
#===========================================================#

import EAGO: preprocess!, lower_problem!, upper_problem!, postprocess!, cut_condition

# Define custom EAGO routines
function EAGO.preprocess!(ext::LowerBoundExt, opt::EAGO.GlobalOptimizer)
    opt._preprocess_feasibility = true
end #function


function EAGO.upper_problem!(ext::LowerBoundExt, opt::EAGO.GlobalOptimizer)
    
    # Extract node information
    nVar = ext.prob.np
    n = opt._current_node
    pLNode = n.lower_variable_bounds[1:nVar]
    pUNode = n.upper_variable_bounds[1:nVar]

    # define and solve upper-bounding problem on sub-interval
    subProb = setup_dyn_optim_problem(ext.prob.g, ext.prob.dgdx, ext.prob.dgdp, ext.prob.ODE_RHS, ext.prob.x0, ext.prob.tSpan, pLNode, pUNode)
    pOpt, JLOpt = local_minimize_J(subProb)
    opt._upper_objective_value = JLOpt
    opt._upper_solution[1:nVar] .= pOpt
    opt._upper_feasibility = true
    opt._cut_add_flag = false

    # println("[pL, pU] = ", [pLNode, pUNode], "ub = ", JLOpt)


    return
end #function


function EAGO.lower_problem!(ext::LowerBoundExt, opt::EAGO.GlobalOptimizer)
    nVar = ext.prob.np
    n = opt._current_node
    pLNode = n.lower_variable_bounds[1:nVar]
    pUNode = n.upper_variable_bounds[1:nVar]
    # @show opt._stack
    
    subProb = setup_dyn_optim_problem(ext.prob.g, ext.prob.dgdx, ext.prob.dgdp, ext.prob.ODE_RHS, ext.prob.x0, ext.prob.tSpan, pLNode, pUNode)
    
    pOpt, JLOpt = ext.lower_bound_func(subProb)
    opt._lower_objective_value = JLOpt
    opt._lower_solution[1:nVar] .= pOpt
    
    opt._lower_feasibility = true
    opt._cut_add_flag = false
    # println("[pL, pU] = ", [pLNode, pUNode], "lb = ", JLOpt)

    return
end #function


function EAGO.postprocess!(ext::LowerBoundExt, opt::EAGO.GlobalOptimizer)
    opt._postprocess_feasibility = true
end # function


EAGO.cut_condition(ext::LowerBoundExt, opt::EAGO.GlobalOptimizer) = false


#===========================================================#
# Local minimization of J (for upper bounding in EAGO)
#===========================================================#

function compute_J_gradient(prob::DynamicOptimProblem, p)

    # S = matrix of dx/dp
    x,S = x_sensitivity(prob, [p])
    
    grad = prob.dgdp(x,p) + prob.dgdx(x,p)'*S
    return grad[1]
end


function local_minimize_J(
    prob::DynamicOptimProblem;
    tol::Float64 = IPOPT_TOL,
    maxIters::Int64 = IPOPT_MAX_ITER,
    print_level::Int64 = 0
    )
        
    J(p) = J_func(prob, [p])
    J_gradient(p) = compute_J_gradient(prob, p)


    model = Model(Ipopt.Optimizer)
    set_optimizer_attribute(model, "print_level", print_level)

    set_optimizer_attribute(model, "tol", tol)
    set_optimizer_attribute(model, "max_iter", maxIters)
    set_optimizer_attribute(model, "mu_strategy", "adaptive")
    set_optimizer_attribute(model, "hessian_approximation", "limited-memory")

    @variable(model, prob.pL[1] <= p <= prob.pU[1])
    @operator(model, obj, 1, J, J_gradient)
    @objective(model, Min, obj(p))

    JuMP.optimize!(model)

    return value(p), objective_value(model)

end #function


#===========================================================#
# Global minimization of J
#===========================================================#

function global_minimize_J(
    prob::DynamicOptimProblem,
    lower_bound_func::Function; 
    tol::Float64=EAGO_TOL,
    print_level::Int64=0
    )

    J(p) = J_func(prob, [p])
    J_gradient(p) = compute_J_gradient(prob, p)

    factory = () -> EAGO.Optimizer(
        SubSolvers(; t=LowerBoundExt(prob, lower_bound_func))
    )
    model = Model(optimizer_with_attributes(factory,
        "unbounded_check" => false,
        "absolute_tolerance" => tol,
        "relative_tolerance" => tol,
        "verbosity" => print_level,
        "output_iterations" => 1,
        "iteration_limit" => Int(100),
        "log_on" => true,
        "log_interval" => 1
    ))

    
    @variable(model, prob.pL[1] <= p <= prob.pU[1])
    @operator(model, obj, 1, J, J_gradient)
    @objective(model, Min, obj(p))
    
    # Solve
    JuMP.optimize!(model)

    EAGOBackend = JuMP.backend(model).optimizer.model
    EAGOLog = EAGOBackend._global_optimizer._log

    # upper and lower bound values
    lowerBoundRecord = EAGOLog.global_lower_bound
    upperBoundRecord = EAGOLog.global_upper_bound
    
    # Number of nodes in BB tree at each iteration
    totalNodeCount = EAGOBackend._global_optimizer._maximum_node_id
    activeNode = EAGOLog.node_count
    
    # Number of EAGO BB iteration required to solve
    iterCount = EAGOBackend._global_optimizer._iteration_count

    return value(p), objective_value(model), iterCount, string(termination_status(model)), totalNodeCount, activeNode, lowerBoundRecord, upperBoundRecord

end #function