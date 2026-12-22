"""Automated Streamlit AppTest checks exercising all sections, widgets, and error paths."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_streamlit_app_all_sections_controls_and_error_paths() -> None:
    """Exercise every visible control, rerun state persistence, and error path."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # Sidebar: enable reproducible seed and adjust bit ordering / alpha
    seed_chk = next(c for c in at.sidebar.checkbox if "Fix Simulator Seed" in c.label)
    seed_chk.set_value(True).run()
    assert not at.exception
    seed_num = next(n for n in at.sidebar.number_input if n.label == "Simulator Seed")
    seed_num.set_value(123).run()
    assert not at.exception

    # Section 1: Test <=5 qubit branch (bar chart of all bitstrings)
    sec1_qubits = next(s for s in at.main.slider if s.label == "Number of Qubits")
    sec1_qubits.set_value(4).run()
    assert at.session_state["cfg_qubits"] == 4
    sec1_shots = next(s for s in at.main.select_slider if s.label == "Number of Shots")
    sec1_shots.set_value(512).run()
    assert at.session_state["cfg_shots"] == 512

    run_btn = next(b for b in at.button if "Run Ideal Quantum Simulation" in b.label)
    run_btn.click().run()
    assert not at.exception
    assert len(at.session_state["ideal_qrng_result"].bitstream) == 4 * 512

    # Section 1: Switch to 8 qubits & 2048 shots (>5 qubit histogram branch)
    sec1_qubits = next(s for s in at.main.slider if s.label == "Number of Qubits")
    sec1_qubits.set_value(8).run()
    sec1_shots = next(s for s in at.main.select_slider if s.label == "Number of Shots")
    sec1_shots.set_value(2048).run()
    run_btn = next(b for b in at.button if "Run Ideal Quantum Simulation" in b.label)
    run_btn.click().run()
    assert not at.exception
    assert len(at.session_state["ideal_qrng_result"].bitstream) == 8 * 2048

    # Section 2: Statistical Analysis (both buttons + alpha change)
    nav_radio = at.sidebar.radio[0]
    nav_radio.set_value("2. Statistical Analysis").run()
    assert not at.exception

    alpha_sel = next(s for s in at.sidebar.selectbox if "Significance Level" in s.label)
    alpha_sel.set_value(0.05).run()

    gen_cls_btn = next(b for b in at.button if "Generate Classical PRNG Baseline" in b.label)
    gen_cls_btn.click().run()
    assert not at.exception
    assert at.session_state["classical_prng_result"] is not None
    assert at.session_state["ideal_qrng_result"] is not None

    both_btn = next(b for b in at.button if "Run Quantum + Classical Comparison" in b.label)
    both_btn.click().run()
    assert not at.exception

    # Section 3: Noise & Debiasing Lab (invalid T2 > 2*T1 guard, valid thermal run, Von Neumann)
    nav_radio = at.sidebar.radio[0]
    nav_radio.set_value("3. Noise & Debiasing Lab").run()
    assert not at.exception

    thermal_chk = next(c for c in at.main.checkbox if "Include Thermal Relaxation Noise" in c.label)
    thermal_chk.set_value(True).run()
    assert not at.exception

    # Invalid T2 > 2*T1 should display error and disable Run Noisy Simulation button
    t2_input = next(n for n in at.main.number_input if "T2" in n.label)
    t2_input.set_value(120_000.0).run()
    assert len(at.error) >= 1
    noisy_btn = next(b for b in at.button if "Run Noisy Simulation" in b.label)
    assert noisy_btn.disabled is True

    # Restore valid T2 <= 2*T1 and run noisy simulation
    t2_input = next(n for n in at.main.number_input if "T2" in n.label)
    t2_input.set_value(40_000.0).run()
    noisy_btn = next(b for b in at.button if "Run Noisy Simulation" in b.label)
    assert noisy_btn.disabled is False
    noisy_btn.click().run()
    assert not at.exception
    assert at.session_state["noisy_qrng_result"] is not None

    vn_btn = next(b for b in at.button if "Apply Von Neumann Extraction" in b.label)
    vn_btn.click().run()
    assert not at.exception
    assert at.session_state["von_neumann_result"] is not None
    assert at.session_state["von_neumann_result"].output_bits > 0

    # Section 4: Random Utilities (bounds, invalid bounds, hex tokens, reset, shortage error)
    nav_radio = at.sidebar.radio[0]
    nav_radio.set_value("4. Random Utilities").run()
    assert not at.exception

    # Generate bounded integers [-10, 10]
    min_inp = next(n for n in at.number_input if n.label == "Min (a)")
    max_inp = next(n for n in at.number_input if n.label == "Max (b)")
    min_inp.set_value(-10).run()
    max_inp.set_value(10).run()
    int_btn = next(b for b in at.button if "Generate Bounded Integers" in b.label)
    int_btn.click().run()
    assert not at.exception
    draws = at.session_state["utility_int_history"]
    assert len(draws) == 10
    assert all(-10 <= d["value"] <= 10 for d in draws)

    # Invalid bounds (min > max) displays clear error
    min_inp = next(n for n in at.number_input if n.label == "Min (a)")
    min_inp.set_value(50).run()
    int_btn = next(b for b in at.button if "Generate Bounded Integers" in b.label)
    int_btn.click().run()
    assert not at.exception
    assert at.session_state["utility_last_error"] is not None
    assert "ValueError" in at.session_state["utility_last_error"]

    # Uppercase hex tokens
    upper_chk = next(c for c in at.main.checkbox if c.label == "Uppercase")
    upper_chk.set_value(True).run()
    hex_btn = next(b for b in at.button if "Generate Hex Tokens" in b.label)
    hex_btn.click().run()
    assert not at.exception
    assert len(at.session_state["utility_hex_history"]) == 3
    assert all(t["token"] == t["token"].upper() for t in at.session_state["utility_hex_history"])

    # Trigger explicit InsufficientBitsError via oversized token request
    hex_chars_input = next(n for n in at.number_input if n.label == "Hex Chars")
    hex_chars_input.set_value(256).run()
    tok_count_input = next(n for n in at.number_input if n.label == "Tokens")
    tok_count_input.set_value(50).run()
    hex_btn = next(b for b in at.button if "Generate Hex Tokens" in b.label)
    hex_btn.click().run()
    assert not at.exception
    assert "InsufficientBitsError" in at.session_state["utility_last_error"]

    # Reset buffer restores remaining bits cleanly
    reset_btn = next(b for b in at.button if "Reset Bitstream Buffer" in b.label)
    reset_btn.click().run()
    assert not at.exception
    assert at.session_state["utility_last_error"] is None
    assert at.session_state["utility_consumer"].bits_consumed == 0

    # Section 5: About & Methodology
    nav_radio = at.sidebar.radio[0]
    nav_radio.set_value("5. About & Methodology").run()
    assert not at.exception
    about_md = "\n".join(m.value for m in at.main.markdown)
    assert "Project Objective" in about_md
    assert "### Core Concepts" in about_md
    assert not about_md.startswith("        ")
