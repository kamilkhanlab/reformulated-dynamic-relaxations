 #=

ConvexEnvelope.jl

Compute convex envelop of cost function g
for use in new lower bounding method
for dynamic global optimization

Written by Steven Chui on 2026-12-05

References

Khajavirad, A., Sahinidis, N.V.: Convex envelopes of products of convex and
component-wise concave functions. Journal of Global Optimization 52(3), 391–
409 (2012) https://doi.org/10.1007/s10898-011-9747-5

Khajavirad, A., Sahinidis, N.V.: Convex envelopes generated from finitely many
compact convex sets. Mathematical Programming 137(1), 371–408 (2013) https:
//doi.org/10.1007/s10107-011-0496-5

=#


const numTol = 1e-8     # numerical tolerance (for handling rounding near 0s)


#===================================================================#
# Convex envelop
#===================================================================#

function compute_optimal_multipliers(xL, xU, x)


    h = Vector{Float64}(undef, 4)
    h[1] = sqrt(xL[1]) - xL[2]
    h[2] = sqrt(xL[1]) - xU[2]
    h[3] = sqrt(xU[1]) - xL[2]
    h[4] = sqrt(xU[1]) - xU[2]

    # deltaH = h[1] - h[2] - h[3] + h[4]
    # if deltaH < 0
    #     throw("deltaH $deltaH needs to be greater than or equal to 0")
    # end
    # @show deltaH

    y1Tilde = (x[1] - xL[1])/(xU[1] - xL[1])
    y2Tilde = (x[2] - xL[2])/(xU[2] - xL[2])

    # Equation 28

    lambda = Vector{Float64}(undef, 4)

    if y1Tilde + y2Tilde >= 1

        state = 1
        lambda[1] = 0
        lambda[2] = 1 - y1Tilde
        lambda[3] = 1 - y2Tilde
        lambda[4] = y1Tilde + y2Tilde - 1

    else

        state = -1
        lambda[1] = 1 - y1Tilde - y2Tilde
        lambda[2] = y2Tilde
        lambda[3] = y1Tilde
        lambda[4] = 0

    end #if
   
    # sort function values at vertices in ascending order
    # and sort lambdas to the same order    
    order = sortperm(h)

    return state, order, h[order], lambda[order]

end #function


function compute_dlambda_dx(xL, xU, state, order)

    dx = xU - xL

    if state == 1
        J = 
        [
             0.0       0.0
            -1/dx[1]     0.0
             0.0      -1/dx[2]
             1/dx[1]     1/dx[2]
        ]
    else
        J = 
        [
            -1/dx[1]   -1/dx[2]
             0.0      1/dx[2]
             1/dx[1]    0.0
             0.0      0.0
        ]
    end

    return J[order, :]
end #function


function compute_gCV_env(xL, xU, xVec, pL, pU, p; numTol=numTol)

    # println("In compute_gCV_env")

    # clamp value of p to within bound
    # avoid error due to numerical precision
    p = clamp(p, pL, pU)
    xVec = clamp.(xVec, xL, xU)


    # println("Going into compute_optimal_multipliers")
    state, _, h, lambda = compute_optimal_multipliers(xL, xU, xVec)


    # Eliminate inactive corners (keep corners with lambda > 0)
    filterOrder = findall(w -> w > numTol, lambda)
    lambdaActive = lambda[filterOrder]
    hActive = h[filterOrder]
    nActive = length(hActive)



    if nActive == 3

        if 0 < h[1] <= h[2] <= h[3] <= h[4]

            return corollary_6_positive(pL, pU, p, hActive, lambdaActive)

        elseif h[1] < 0 <= h[2] <= h[3] <= h[4]

            return corollary_3(pL, pU, p, hActive, lambdaActive)

        elseif h[1] <= h[2] < 0 <= h[3] <= h[4]

            if state == 1
                return corollary_4_part_i(pL, pU, p, hActive, lambdaActive)
            else

                return corollary_3(pL, pU, p, hActive, lambdaActive)
            end #if


        elseif h[1] <= h[2] <= h[3] <= h[4] <= 0

            return corollary_6_negative(pL, pU, p, hActive, lambdaActive)

        end # inner if

    elseif nActive == 1
        return one_active_vertex(pL, pU, p, hActive, lambdaActive)


    elseif nActive == 2
        throw("only 2 vertices are active")

    end #main if

    throw("Unexpected case")


end #function

function compute_gCV_env_gradient_lower_bound(grad, xL, xU, xVec, pL, pU, p; numTol=numTol)

    # clamp value of p to within bound
    # avoid error due to numerical precision
    p = clamp(p, pL, pU)
    xVec = clamp.(xVec, xL, xU)

    state, order, h, lambda = compute_optimal_multipliers(xL, xU, xVec)

    # Eliminate inactive corners (keep corners with lambda > 0)
    filterOrder = findall(w -> w > numTol, lambda)
    lambdaActive = lambda[filterOrder]
    hActive = h[filterOrder]
    nActive = length(hActive)
    dLambdadx = compute_dlambda_dx(xL, xU, state, order)[filterOrder, :]


    if nActive == 3

        if 0 < h[1] <= h[2] <= h[3] <= h[4]

            dPhidLamda, dPhidP = corollary_6_positive_gradient(pL, pU, p, hActive, lambdaActive)

        elseif h[1] < 0 <= h[2] <= h[3] <= h[4]

            dPhidLamda, dPhidP = corollary_3_gradient(pL, pU, p, hActive, lambdaActive)

        elseif h[1] <= h[2] < 0 <= h[3] <= h[4]

            if state == 1
                dPhidLamda, dPhidP = corollary_4_part_i_gradient(pL, pU, p, hActive, lambdaActive)
            else
                # @show hActive
                # @show lambdaActive
                dPhidLamda, dPhidP = corollary_3_gradient(pL, pU, p, hActive, lambdaActive)
            end #if


        elseif h[1] <= h[2] <= h[3] <= h[4] <= 0

            dPhidLamda, dPhidP = corollary_6_negative_gradient(pL, pU, p, hActive, lambdaActive)

        end # inner if

    elseif length(hActive) == 1

        grad[1:(end-1)] .= 0.0
        grad[end] = one_active_vertex_gradient(pL, pU, p, hActive, lambdaActive)
        return

    elseif length(hActive) == 2
        throw("only 2 vertices are active")
        # return two_active_vertices(pL, pU, p, hActive, lambdaActive)

    end # main if

    grad[1:(end-1)] .= (dPhidLamda'*dLambdadx)'
    grad[end] = dPhidP

    return

end #function

function compute_gCV_env_gradient_cv(grad, xL, xU, xVec, pL, pU, p; numTol = numTol)

    # clamp value of p to within bound
    # avoid error due to numerical precision
    p = clamp(p, pL, pU)
    xVec = clamp.(xVec, xL, xU)

    state, order, h, lambda = compute_optimal_multipliers(xL, xU, xVec)


    # Eliminate inactive corners (keep corners with lambda > 0)
    filterOrder = findall(w -> w > numTol, lambda)
    lambdaActive = lambda[filterOrder]
    hActive = h[filterOrder]
    nActive = length(hActive)
    dLambdadx = compute_dlambda_dx(xL, xU, state, order)[filterOrder, :]


    if nActive == 3


        if 0 < h[1] <= h[2] <= h[3] <= h[4]

            dPhidLamda, _ = corollary_6_positive_gradient(pL, pU, p, hActive, lambdaActive)

        elseif h[1] < 0 <= h[2] <= h[3] <= h[4]

            dPhidLamda, _ = corollary_3_gradient(pL, pU, p, hActive, lambdaActive)

        elseif h[1] <= h[2] < 0 <= h[3] <= h[4]

            if state == 1
                dPhidLamda, _ = corollary_4_part_i_gradient(pL, pU, p, hActive, lambdaActive)
            else
                # @show hActive
                # @show lambdaActive
                dPhidLamda, _ = corollary_3_gradient(pL, pU, p, hActive, lambdaActive)
            end #if


        elseif h[1] <= h[2] <= h[3] <= h[4] <= 0

            dPhidLamda, _ = corollary_6_negative_gradient(pL, pU, p, hActive, lambdaActive)
        end #

    elseif nActive == 1
        dPhidLamda, _ = one_active_vertex_gradient(pL, pU, p, hActive, lambdaActive)

    elseif nActive == 2
        throw("only 2 vertices are active")
    end #if



    grad .= (dPhidLamda'*dLambdadx)'

    return

end #function


"""
Derived from Equation CX1 
in K&S (2013)
"""
function one_active_vertex(pL, pU, p, h, lam)

    if h[1] > 0
        return exp(-p)*h[1]
    elseif h[1] < 0
        delF = exp(-pU) - exp(-pL)
        delP = pU - pL
        return (exp(-pL) + delF*(p - pL)/delP)*h[1]
    elseif h[1] == 0
        return 0
    end

    throw("Unexpected case")

end #function

function one_active_vertex_gradient(pL, pU, p, h, lam)

    if h[1] > 0
        return -exp(-p)*h[1]

    elseif h[1] < 0

        delF = exp(-pU) - exp(-pL)
        delP = pU - pL
        return h[1]*(delF/delP)

    elseif h[1] == 0
        return 0
    end


end #function


"""
Corollary 3 of K+S (2012)
"""
function corollary_3(pL, pU, p, h, lambda)

    tau = log(exp(-1), h[3]/h[2])

    r1 = (1 - lambda[3])*pL + lambda[3]*min(pU, tau*pL)
    r2 = lambda[1]*pL + lambda[2]*max(pL, log(exp(-1), h[3]/h[2])*pU) + lambda[3]*pU
    r3 = lambda[1]*pL + (1 - lambda[1])*pU

    if pL <= p <= r1

        frac = (p - (lambda[1] + lambda[2])*pL)/lambda[3]
        return (lambda[1]*h[1] + lambda[2]*h[2])*exp(-pL) + lambda[3]*exp(-frac)*h[3]

    elseif r1 <= p <= r2

        frac = (p - lambda[1]*pL)/(lambda[2] + lambda[3])
        Omega = exp((lambda[2]*log(h[2]) + lambda[3]*log(h[3]))/(lambda[2] + lambda[3]))
        return lambda[1]*exp(-pL)*h[1] + (lambda[2] + lambda[3])*exp(-frac)*Omega

    elseif r2 <= p <= r3
        frac = (p - lambda[1]*pL - lambda[3]*pU)/lambda[2]
        return lambda[1]*exp(-pL)*h[1] + lambda[2]*exp(-frac)*h[2] + lambda[3]*exp(-pU)*h[3]

    elseif r3 <= p <= pU
        deltaF = exp(-pU) - exp(-pL)
        deltaX = pU - pL
        return (deltaF/deltaX)*(p - pU)*h[1] + (lambda[1]*h[1] + lambda[2]*h[2] + lambda[3]*h[3])*exp(-pU)

    end

    throw("Unexpected case")


end #function


function corollary_3_gradient(pL, pU, p, h, lambda)

    tau = log(exp(-1), h[3]/h[2])

    r1 = (1 - lambda[3])*pL + lambda[3]*min(pU, tau*pL)
    r2 = lambda[1]*pL + lambda[2]*max(pL, tau*pU) + lambda[3]*pU
    r3 = lambda[1]*pL + (1 - lambda[1])*pU

    if pL <= p <= r1

        frac = (p - (lambda[1] + lambda[2])*pL)/lambda[3]

        dConvdLambda = 
		[
            h[1]*exp(-pL) + pL*h[3]*exp(-frac),
            h[2]*exp(-pL) + pL*h[3]*exp(-frac),
            h[3]*exp(-frac)*(1 + frac)
        ]

        dConvdp = -h[3]*exp(-frac)



    elseif r1 <= p <= r2

        frac = (p - lambda[1]*pL)/(lambda[2] + lambda[3])

        logOmega = (lambda[2]*log(h[2]) + lambda[3]*log(h[3])) /
                   (lambda[2] + lambda[3])
				   
        dConvdLambda = 
		[
            h[1]*exp(-pL) + pL*exp(logOmega - frac),
            exp(logOmega - frac)*(1 + log(h[2]) - logOmega + frac),
            exp(logOmega - frac)*(1 + log(h[3]) - logOmega + frac)
        ]

        dConvdp = -exp(logOmega - frac)



    elseif r2 <= p <= r3

        frac = (p - lambda[1]*pL - lambda[3]*pU)/lambda[2]

        dConvdLambda = [
            h[1]*exp(-pL) + pL*h[2]*exp(-frac),
            h[2]*exp(-frac)*(1 + frac),
            h[3]*exp(-pU) + pU*h[2]*exp(-frac)
        ]

        dConvdp = -h[2]*exp(-frac)

    elseif r3 <= p <= pU

        deltaF = exp(-pU) - exp(-pL)
        deltaX = pU - pL

        dConvdLambda = 
		[
            h[1]*exp(-pL),
            h[2]*exp(-pU),
            h[3]*exp(-pU)
        ]

        dConvdp = h[1]*(deltaF/deltaX)

    else
        throw("Unexpected case")
    end

    return dConvdLambda, dConvdp


end


"""
Corollary 4 Part (i) of K+S (2012)
"""
function corollary_4_part_i(pL, pU, p, h,lambda)

    r4 = lambda[3]*pU + (1 - lambda[3])*pL
    r5 = lambda[1]*pL + (1 - lambda[1])*pU

    if pL <= p <= r4

        frac = (p - (1 - lambda[3])*pL)/lambda[3]
        return (lambda[1]*h[1] + lambda[2]*h[2])*exp(-pL) + lambda[3]*exp(-frac)*h[3]

    elseif r4 <= p <= r5

        delF = exp(-pU) - exp(-pL)
        delP = pU - pL
        return lambda[1]*exp(-pL)*h[1] + delF/delP*(p - lambda[1]*pL - (1 - lambda[1])*pU)*h[2] + (lambda[2]*h[2] + lambda[3]*h[3])*exp(-pU)

    elseif r5 <= p <= pU

        delF = exp(-pU) - exp(-pL)
        delP = pU - pL
        return (delF/delP)*(p - pU)*h[1] + (lambda[1]*h[1] + lambda[2]*h[2] + lambda[3]*h[3])*exp(-pU)

    end #if

end #function 


function corollary_4_part_i_gradient(pL, pU, p, h,lambda)

    r4 = lambda[3]*pU + (1 - lambda[3])*pL
    r5 = lambda[1]*pL + (1 - lambda[1])*pU

    delF = exp(-pU) - exp(-pL)
    delP = pU - pL

    if pL <= p <= r4

        frac = (p - (1 - lambda[3])*pL)/lambda[3]
        dConvdLambda = 
        [
            h[1]*exp(-pL),
            h[2]*exp(-pL),
            h[3]*exp(-frac)*(1 + (p-pL)/lambda[3])
        ]

        dConvdp = - h[3]*exp(-frac)

    elseif r4 <= p <= r5


        dConvdLambda = 
        [
            h[1]*exp(-pL) + delF*h[2],
            h[2]*exp(-pU),
            h[3]*exp(-pU),
        ]

        dConvdp = (delF/delP)*h[2]

    elseif r5 <= p <= pU


        dConvdLambda = 
        [
            h[1]*exp(-pU),
            h[2]*exp(-pU),
            h[3]*exp(-pU)
        ]

        dConvdp = (delF/delP)*h[1]
        
    end #if

    return dConvdLambda, dConvdp

end #function 


"""
Corollary 6 of K+S (2013) Finite set
"""
function corollary_6_positive(pL, pU, p, h, lambda)
    
    a = exp(-1)

    r1 = min((lambda[1] + lambda[2])*pL + lambda[3]*pU, pL + lambda[3]*log(a, h[2]/h[3]))
    r2 = pL + lambda[3]*log(a, h[2]/h[3])
    r3 = min(pL + lambda[2]*log(a, h[1]/h[2]) + lambda[3]*log(a, h[1]/h[3]), lambda[1]*pL + lambda[2]*log(a, h[3]/h[2]) + (lambda[2] + lambda[3])*pU)
    r4 = lambda[1]*pL + lambda[2]*max(pL, pU + log(a, h[3]/h[2]))
    r5 = lambda[1]*pL + lambda[2]*min(pL + log(a, h[1]/h[2]), pU) + lambda[3]*pU
    r6 = pL + lambda[2]*log(a,h[1]/h[2]) + lambda[3]*log(a, h[1]/h[3])
    r7 = pU + lambda[1]*log(a,h[3]/h[1]) + lambda[2]*log(a, h[3]/h[2])
    r8 = max(pU + lambda[1]*log(a, h[3]/h[1]) + lambda[2]*log(a,h[3]/h[2]), (lambda[1] + lambda[2])*pL + lambda[3]*pU + lambda[2]*log(a, h[1]/h[2]))
    r9 = pU + lambda[1]*log(a, h[2]/h[1])
    r10 = max(pU + lambda[1]*log(a, h[2]/h[1]), lambda[1]*pL + (lambda[2] + lambda[3])*pU)


    if pL <= p <= r1
        frac = (p - (lambda[1] + lambda[2])*pL)/lambda[3]
        return (lambda[1]*h[1] + lambda[2]*h[2])*a^pL + lambda[3]*(a^frac)*h[3]

    elseif r2 <= p <= r3
        frac = (p - lambda[1]*pL)/(lambda[2] + lambda[3])
        inv_frac = 1/(lambda[2] + lambda[3])
        return lambda[1]*exp(-pL)*h[1] + (lambda[2] + lambda[3])*exp(-frac)*((h[2]^lambda[2] * h[3]^lambda[3])^inv_frac)
    
    elseif r4 <= p <= r5
        frac = (p - lambda[1]*pL - lambda[3]*pU)/lambda[2]
        return lambda[1]*exp(-pL)*h[1] + lambda[2]*exp(-frac)*h[2] + lambda[3]*exp(-pU)*h[3]

    elseif r6 <= p <= r7
        return h[1]^lambda[1] * h[2]^lambda[2] * h[3]^lambda[3] * exp(-p)

    elseif r8 <= p <= r9
        frac = (p - lambda[3]*pU)/(lambda[1] + lambda[2])
        inv_frac = 1/(lambda[1] + lambda[2])
        return (lambda[1] + lambda[2])*exp(-frac) * (h[1]^lambda[1] * h[2]^lambda[2])^inv_frac + lambda[3]*exp(-pU)*h[3]
    

    elseif r10 <= p <= pU
        frac = (p - (lambda[2] + lambda[3])*pU)/lambda[1]
        return lambda[1]*exp(-frac)*h[1] + (lambda[2]*h[2] + lambda[3]*h[3])*exp(-pU)


    end #if

    throw("Unexpected case")

end #function


function corollary_6_positive_gradient(pL, pU, p, h, lambda)

    a = exp(-1)
    r1 = min((lambda[1] + lambda[2])*pL + lambda[3]*pU, pL + lambda[3]*log(a, h[2]/h[3]))
    r2 = pL + lambda[3]*log(a, h[2]/h[3])
    r3 = min(pL + lambda[2]*log(a, h[1]/h[2]) + lambda[3]*log(a, h[1]/h[3]), lambda[1]*pL + lambda[2]*log(a, h[3]/h[2]) + (lambda[2] + lambda[3])*pU)
    r4 = lambda[1]*pL + lambda[2]*max(pL, pU + log(a, h[3]/h[2]))
    r5 = lambda[1]*pL + lambda[2]*min(pL + log(a, h[1]/h[2]), pU) + lambda[3]*pU
    r6 = pL + lambda[2]*log(a,h[1]/h[2]) + lambda[3]*log(a, h[1]/h[3])
    r7 = pU + lambda[1]*log(a,h[3]/h[1]) + lambda[2]*log(a, h[3]/h[2])
    r8 = max(pU + lambda[1]*log(a, h[3]/h[1]) + lambda[2]*log(a,h[3]/h[2]), (lambda[1] + lambda[2])*pL + lambda[3]*pU + lambda[2]*log(a, h[1]/h[2]))
    r9 = pU + lambda[1]*log(a, h[2]/h[1])
    r10 = max(pU + lambda[1]*log(a, h[2]/h[1]), lambda[1]*pL + (lambda[2] + lambda[3])*pU)


    if pL <= p <= r1
        frac = (p - (lambda[1] + lambda[2])*pL)/lambda[3]
        
        dConvdLambda = 
        [
            h[1]*exp(-pL) + pL*h[3]*exp(-frac),
            h[2]*exp(-pL) + pL*h[3]*exp(-frac),
            (1 + frac)*h[3]*exp(-frac)
        ]

        dConvdp = -h[3]*exp(-frac)


    elseif r2 <= p <= r3
        denom = (lambda[2] + lambda[3])
        frac = (p - lambda[1]*pL)/denom
        power = (h[2]^lambda[2] * h[3]^lambda[3])^(1/denom)


        dConvdLambda = 
        [
            h[1]*exp(-pL) + pL*power*exp(-frac),
            power*exp(-frac)*(1 + frac + log(h[2]) - log(power)),
            power*exp(-frac)*(1 + frac + log(h[3]) - log(power))
        ]

        dConvdp = -power*exp(-frac)


    
    elseif r4 <= p <= r5
        frac = (p - lambda[1]*pL - lambda[3]*pU)/lambda[2]
        
        dConvdLambda = [
            h[1]*exp(-pL) + pL*h[2]*exp(-frac),
            (1 + frac)*h[2]*exp(-frac),
            h[3]*exp(-pU) + pU*h[2]*exp(-frac)
        ]

        dConvdp = -h[2]*exp(-frac)

    elseif r6 <= p <= r7

        F = h[1]^lambda[1] * h[2]^lambda[2] * h[3]^lambda[3] * exp(-p)
        
        dConvdLambda = F*[log(h[1]), log(h[2]), log(h[3])]

        dConvdp = -F

    elseif r8 <= p <= r9
        denom = (lambda[1] + lambda[2])
        frac = (p - lambda[3]*pU)/denom
        power = (h[1]^lambda[1] * h[2]^lambda[2])^(1/denom)


        dConvdLambda =
            [
                exp(-frac)*power*(1 + frac + log(h[1]) - log(power)),
                exp(-frac)*power*(1 + frac + log(h[2]) - log(power)),
                h[3]*exp(-pU) + pU*exp(-frac)*power
            ]

        dConvdp = -exp(-frac)*power

    elseif r10 <= p <= pU
        frac = (p - (lambda[2] + lambda[3])*pU)/lambda[1]
        
        dConvdLambda = 
        [
            (1 + frac)*h[1]*exp(-frac),
            h[2]*exp(-pU) + pU*h[1]*exp(-frac),
            h[3]*exp(-pU) + pU*h[1]*exp(-frac)
        ]

        dConvdp = -h[1]*exp(-frac)


    end #if

    return dConvdLambda, dConvdp

end #function



function corollary_6_negative(pL, pU, p, h, lambda)

    delF = exp(-pU) - exp(-pL)
    delP = pU - pL

    r1 = (1 - lambda[3])*pL + lambda[3]*pU
    r2 = lambda[1]*pL + (1 - lambda[1])*pU

    if pL <= p <= r1

        return (lambda[1]*h[1] + lambda[2]*h[2] + lambda[3]*h[3])*exp(-p) + (delF/delP)*(p - pL)*h[3]

    elseif r1 <= p <= r2

        return (lambda[1]*h[1] + lambda[2]*h[2])*exp(-p) + (delF/delP)*(p - (1 - lambda[3])*pL - lambda[3]*pU)*h[2] + lambda[3]*exp(-pU)*h[3]

    elseif r2 <= p <= pU

        return (delF / delP)*(p - pU)*h[1] + (lambda[1]*h[1] + lambda[2]*h[2] + lambda[3]*h[3])*exp(-pU)

    end #if

    throw("Unexpected case")


end #function



function corollary_6_negative_gradient(pL, pU, p, h, lambda)

    delF = exp(-pU) - exp(-pL)
    delP = pU - pL

    r1 = (1 - lambda[3])*pL + lambda[3]*pU
    r2 = lambda[1]*pL + (1 - lambda[1])*pU

    # dConvdLambda = zeros(3)
    dConvdLambda = Vector{Float64}(undef, 3)
    dConvdp = 0.0

    if pL <= p <= r1

        dConvdLambda =
            [
                h[1]*exp(-p),
                h[2]*exp(-p),
                h[3]*exp(-p),
            ]

        dConvdp = -(h[1]*lambda[1] + h[2]*lambda[2] + h[3]*lambda[3])*exp(-p) + (delF/delP)*h[3]

    elseif r1 <= p <= r2

        dConvdLambda =
            [
                h[1]*exp(-p),
                h[2]*exp(-p),
                h[2]*exp(-pL) + (h[3] - h[2])*exp(-pU)
            ]

        dConvdp = -(h[1]*lambda[1] + h[2]*lambda[2])*exp(-p) + (delF/delP)*h[2]

    elseif r2 <= p <= pU

        dConvdLambda =
            [
                h[1]*exp(-pU),
                h[2]*exp(-pU),
                h[3]*exp(-pU)
            ]

        dConvdp = (delF/delP)*h[1]

    end #if

    # @show dConvdLambda

    return dConvdLambda, dConvdp


end #function


#---------------------------------------------------------------------------------#
# Convex envelope and new lower bound
#---------------------------------------------------------------------------------#


function JCV_env(
    prob::DynamicOptimProblem,
    p::Float64;
    tol = IPOPT_TOL,
    maxIters = IPOPT_MAX_ITER,
    printLevel::Int64=0
    )

    nx, np = [prob.nx, prob.np]
    pL = prob.pL[1]
    pU = prob.pU[1]


    xBIntv,_ = x_relax(prob, prob.pL)
    xL = inf.(xBIntv)
    xU = sup.(xBIntv)

    _, xRIntv = x_relax(prob, [p])

    # Setup splat functions for JuMP
    gCV_opt(x...) = compute_gCV_env(xL, xU, collect(x), pL, pU, p)
    gCV_opt_grad(grad, x...) = compute_gCV_env_gradient_cv(grad, xL, xU, collect(x), pL, pU, p)
    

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
    
    # Solve optimization problem
    JuMP.optimize!(model)


    return value(x), objective_value(model)
end #function


function JL_env(
    prob::DynamicOptimProblem;
    tol::Float64 = IPOPT_TOL,
    maxIters::Int64 = IPOPT_MAX_ITER,
    printLevel::Int64=0
    )
    
    # Defining constants
    nx, np = [prob.nx, prob.np]
    pL = prob.pL[1]
    pU = prob.pU[1]

    # Compute state bounds
    xBIntv,_ = x_relax(prob, prob.pL)
    xL = inf.(xBIntv)
    xU = sup.(xBIntv)

    # Defining functions
    g_cv_env(y...) = compute_gCV_env(xL, xU, collect(y[1:2]), pL, pU, y[3])
    g_cv_env_grad(grad,y...) = compute_gCV_env_gradient_lower_bound(grad, xL, xU, collect(y[1:2]), pL, pU, y[3])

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

    @variable(model, xL[i] <= x[i = 1:nx] <= xU[i])
    # set_start_value.(x, xL)

    @variable(model, prob.pL[i] <= p[i = 1:np] <= prob.pU[i])
    # set_start_value.(p, pL)

    @variable(model, indX[i = 1:nx] in Parameter(i))


    @operator(model, obj, (nx + np), g_cv_env, g_cv_env_grad)
    @operator(model, xcv, (np + 1), xCV_opt, xCV_opt_grad)
    @operator(model, xcc, (np + 1), xCC_opt, xCC_opt_grad)


    @objective(model, Min, obj(x..., p...))
    @constraint(model, cv_constr[i=1:nx], xcv(p...,indX[i]) <= x[i])
    @constraint(model, cc_constr[i=1:nx], xcc(p...,indX[i]) >= x[i])

    JuMP.optimize!(model)


    return value(p)[1], objective_value(model)

end #function
