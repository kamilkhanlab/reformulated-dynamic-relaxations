#=

PlottingTools.jl

Functions for generating plots.

Written by Steven Chui on 2026-12-05

=#

using Plots, LaTeXStrings
pythonplot()

default(
    lw=1.5,
    guidefontsize=12,
    tickfontsize=12,
    legendfontsize = 12,
    framestyle=:box,
    legend=:outerright,
    grid = false, 
    dpi=300
)


function plot_global_lower_bounds_over_iterations(
    lowerBoundTuple::Tuple,
    legendLabel::Vector,
    markerShape::Vector,
    markerSize::Vector,
    markerColor::Vector
    )

    fig = plot(
        xlabel="B&B iteration",
        ylabel="Global lower bound",
        legend=:bottomright
    )

    for i in 1:length(legendLabel)
        plot!(
            fig,
            1:length(lowerBoundTuple[i]),
            lowerBoundTuple[i],
            label = legendLabel[i],
            marker = markerShape[i],
            markersize=markerSize[i],
            markercolor=:transparent,
            markerstrokecolor=markerColor[i],
            c = markerColor[i]
        )
    end #for

    return fig

end #function
