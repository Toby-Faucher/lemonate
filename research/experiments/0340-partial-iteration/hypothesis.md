# Play the better root move found by an interrupted iteration (exp 0340)

When the clock cuts an iteration short, main drops all of it and plays the last finished iteration's move. But the previous choice is searched first at the root, so a move that has since raised alpha was found better than it at the deeper depth. Play that one. The root also searches the previous choice first by name (`root_hint`), not by its TT entry, which a failed-low search can overwrite with another move.

Base `104ad52`, candidate `c5f16fd`. SPRT [0, 10], alpha 0.05, beta 0.2, bawn, 10+0.1.
