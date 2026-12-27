using SwissVAMyKnife, Documenter

# plots without a display
ENV["GKSwstype"] = "100"

DocMeta.setdocmeta!(SwissVAMyKnife, :DocTestSetup, :(using SwissVAMyKnife); recursive=true)
makedocs(modules = [SwissVAMyKnife],
         sitename = "SwissVAMyKnife.jl",
         format = Documenter.HTML(edit_link="main"),
         pages = Any[
            "Home" => "index.md",
            "Quick start" => "quickstart.md",
            "Config files" => "config.md",
            "Background" => [
                "Tomographic printing" => "background.md",
                "Light in the vial" => "physics.md",
                "Real world application" => "real_world_application.md",
            ],
            "Wave optics" => "wave_optics.md",
            "Comparison with Dr.TVAM" => "comparison.md",
            "Functions" => "functions.md",
         ],
        )

deploydocs(repo = "github.com/EPFL-LAPD/SwissVAMyKnife.jl.git", devbranch="main")
