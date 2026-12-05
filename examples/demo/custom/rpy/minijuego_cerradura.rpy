# Código escrito a mano. La fábrica copia esta carpeta a game/custom/ y nunca la modifica.

label minijuego_cerradura(dificultad=1):
    if factory_testing:
        # Durante los testcases el minijuego se da por ganado.
        return True
    $ objetivo = renpy.random.randint(1, 3 + dificultad)
    $ intento = renpy.input("Gira el anillo (1-[3 + dificultad]):", allow="0123456789", length=1) or "0"
    if int(intento) == objetivo:
        "Clic. La cerradura cede."
        return True
    "El anillo se atasca."
    return False
