#=
Example1.jl

# Written by Steven Chui on 2026-02-17
=# 


include("../../src/TsoukalasMitsos.jl")
include("ODERelaxationSubgradient-Ex1.jl")

g(x,p) = p[1]*(3*x[2] + 2*p[1]) - 0.5*p[1]*(x[1]^3 + x[2] + 10) 

dgdx(x,p) = 
[
    -1.5*p[1]*x[1]^2,
    2.5*p[1]
]

dgdp(x,p) = [3*x[2] + 4*p[1] - 0.5*(x[1]^3 + x[2] + 10)]

f(x,p,t) = 
[
    0.002*p[1]*(x[2] - x[1]) + 0.3,
    -0.05*p[1]*(x[2] - p[1]) - 0.3
]


x0(p) = [0.5, 1.0] .+ 0.2*p

pL = -7.5
pU = 5.0 
tSpan = (0.0, 3.0)
prob = setup_dyn_optim_problem(g, dgdx, dgdp, f, x0, tSpan, pL, pU)


MResult = global_minimize_J(prob, JL_M)
GMBResult = global_minimize_J(prob, JL_GMB)

#============================================================#
# CONVERGENCE PLOT
#============================================================#

fig = plot_global_lower_bounds_over_iterations(
    (MResult[end-1], GMBResult[end-1]),
    [L"J^L", L"J^{GMB,L}"],
    [:circle, :diamond],
    [7, 7],
    [:blue, :green]
)

savefig(fig, "examples/example1/ex1_convergence.png")

#============================================================#
# GENERATE RELAXATION DATA
#============================================================#

using DelimitedFiles

header = ['p' 'J' "J-GMB-CV" "J-M-CV" "J-M-L" "J-GMB-L" "J-IAB-L" ]
filePath = "examples/example1/ex1_relaxation_data.csv"
writedlm(filePath, header, ',')

nMesh = 200
pRange = range(prob.pL[1], prob.pU[1], length = nMesh)

JGMBL = JL_GMB(prob)[end]
JIABL = JL_IAB(prob)[end]

for p in pRange

    row = [p J_func(prob, [p]) JCV_GMB(prob, p) JCV_M(prob, [p])[end] JL_M(prob)[end] JGMBL JIABL]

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
    label=[L"J" L"J^{GMB,cv}" L"J^{cv}" L"J^{L}" L"J^{GMB,L}" L"J^{IAB,L}"],
    c = [:black :green :blue :blue :green :red],
    ls = [:solid :solid :solid :dash :dash :dash],
    xlabel = L"p",
    ylabel = L"J"
)

savefig(figR, "examples/example1/ex1_relaxations.png")