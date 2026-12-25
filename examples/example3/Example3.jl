#=
Example3.jl

To demonstrate usage of alphaBB relaxation
for g^{cv} in place of McCormick relaxations 


Applying Tsoukalas-Mitsos convex relaxation
in dynamic global optimization

# Written by Steven Chui on 2026-02-17
=#

include("../../src/TsoukalasMitsos.jl")
include("ODERelaxationSubgradient-Ex3.jl")
include("ConvexEnvelope.jl")


# cost_func adapted from "Convex envelops of products" Example 3
g(x,p) = (sqrt(x[1]) - x[2])*exp(-p[1])

dgdx(x,p) = 
[
    0.5 / sqrt(x[1]) * exp(-p[1]),
    -exp(-p[1])
]

dgdp(x,p) = [-(sqrt(x[1]) - x[2]) * exp(-p[1])]


f(x,p,t) = 
[
    0.002*p[1]*(-x[2] - x[1] + p[1]),
    -0.1*p[1]*x[2]
]

x0(p) = [0.5, 1.0] .+ 0.2*p #worked

pL = 0.0
pU = 5.0
tSpan = (0.0, 3.0)

prob = setup_dyn_optim_problem(g, dgdx, dgdp, f, x0, tSpan, pL, pU)


envResult = global_minimize_J(prob, JL_env)
GMBResult = global_minimize_J(prob, JL_GMB)

#============================================================#
# CONVERGENCE PLOT
#============================================================#

fig = plot_global_lower_bounds_over_iterations(
    (envResult[end-1], GMBResult[end-1]),
    [L"J^L", L"J^{GMB,L}"],
    [:circle, :diamond],
    [7, 7],
    [:blue, :green]
)

savefig(fig, "examples/example3/ex3_convergence.png")




#============================================================#
# GENERATE RELAXATION DATA
#============================================================#

using DelimitedFiles

header = ['p' 'J' "J-GMB-CV" "J-GMB-L" "J-IAB-L" "J-ENV-CV" "J-ENV-L"]
filePath = "examples/example3/ex3_relaxation_data.csv"
writedlm(filePath, header, ',')

nMesh = 200
pRange = range(prob.pL[1], prob.pU[1], length = nMesh)

JGMBL = JL_GMB(prob)[end]
JIABL = JL_IAB(prob)[end]
JENVL = JL_env(prob)[end]

for p in pRange

    row = [p J_func(prob, [p]) JCV_GMB(prob, p) JGMBL JIABL JCV_env(prob, p)[end] JENVL]

    open(filePath, "a") do io
        writedlm(io, row, ',')
    end

end #for

#============================================================#
# PLOT RELAXATION
#============================================================#

using Plots, LaTeXStrings
pythonplot()


data = readdlm(filePath, ',', skipstart=1)

figR = plot(
    data[:,1],
    data[:,2:end],
    label=[L"J" L"J^{GMB,cv}" L"J^{GMB,L}" L"J^{IAB,L}" L"J^{cv}" L"J^{L}"],
    c = [:black :green :green :red :blue :blue],
    ls = [:solid :solid :dash :dash :solid :dash],
    xlabel = L"p",
    ylabel = L"J"
)

savefig(figR, "examples/example3/ex3_relaxations.png")
