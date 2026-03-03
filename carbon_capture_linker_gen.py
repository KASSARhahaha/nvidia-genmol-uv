"""
碳捕集超级碱配体 Linker 生成
Carbon Capture Super-Base Ligand Linker Generation

Uses NVIDIA GenMol (discrete diffusion) to generate novel linker molecules
that bridge two super-base fragments for CO2 capture applications.

Super-base classes considered
──────────────────────────────
* Guanidine       (NC(=N)N core)  – pKa ~13 in MeCN, reacts with CO2 → carbamate
* TMG             (tetramethylguanidine) – pKa 23 in MeCN
* Cyclic guanidine (TBD-inspired) – bicyclic, pKa 25 in MeCN
* Amidine         (DBU-inspired)  – pKa 24 in MeCN, reversible CO2 activation
* Proton-sponge amine             – two periplanar N atoms for very strong basicity

Usage
──────
# Two-step linker design (recommended):
  python carbon_capture_linker_gen.py --checkpoint ./model.ckpt --num-samples 30

# One-step linker design:
  python carbon_capture_linker_gen.py --checkpoint ./model.ckpt --one-step

# Custom output:
  python carbon_capture_linker_gen.py -c ./model.ckpt -n 50 -o results.csv

Reference: Lee et al., "GenMol: A Drug Discovery Generalist with Discrete
Diffusion", ICML 2025.
"""

import os
import sys
import csv
import argparse
from datetime import datetime

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import warnings
warnings.filterwarnings('ignore')

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED, rdMolDescriptors
RDLogger.DisableLog('rdApp.*')


# ─── Super-Base Fragment Library ─────────────────────────────────────────────
#
# Each entry: (frag_A, frag_B, description, notes)
# Attachment points [1*] / [2*] mark where the generated linker will bond.
# The model generates a bridge molecule that contains both frag_A and frag_B
# as substructures.
#
# For CO2 capture the key functional groups must remain intact; we therefore
# attach the linker at a *secondary* nitrogen or pendant alkyl position so the
# principal basicity site is preserved.
# ─────────────────────────────────────────────────────────────────────────────

SUPERBASE_PAIRS = [
    # ── Symmetric guanidine ──────────────────────────────────────────────────
    (
        '[1*]NC(=N)N',
        '[2*]NC(=N)N',
        'bis-guanidine (symmetric)',
        'Linker bridges two guanidinium NH2 groups; pKa ~13 (H2O).',
    ),
    # ── Symmetric TMG ────────────────────────────────────────────────────────
    (
        '[1*]N(C)C(=N)N(C)C',
        '[2*]N(C)C(=N)N(C)C',
        'bis-TMG (tetramethylguanidine)',
        'Linker at tertiary N; imine =NH free for CO2 binding. pKa 23 (MeCN).',
    ),
    # ── Symmetric cyclic guanidine (TBD-like) ────────────────────────────────
    (
        '[1*]N1CCNC(=N)CC1',
        '[2*]N1CCNC(=N)CC1',
        'bis-cyclic-guanidine (TBD-inspired)',
        'Bicyclic guanidine; linker at bridge N. pKa ~26 (MeCN).',
    ),
    # ── Symmetric cyclic amidine (DBU-like) ──────────────────────────────────
    (
        '[1*]N1CCCC=N1',
        '[2*]N1CCCC=N1',
        'bis-amidine (DBU-inspired)',
        'Cyclic amidine; reversible CO2 activation. pKa 24 (MeCN).',
    ),
    # ── Mixed: guanidine + cyclic guanidine ──────────────────────────────────
    (
        '[1*]NC(=N)N',
        '[2*]N1CCNC(=N)CC1',
        'guanidine–cyclic-guanidine (mixed)',
        'Asymmetric bis-superbase for cooperative CO2 binding.',
    ),
    # ── Mixed: TMG + amidine ─────────────────────────────────────────────────
    (
        '[1*]N(C)C(=N)N(C)C',
        '[2*]N1CCCC=N1',
        'TMG–amidine (mixed)',
        'Combines high-pKa TMG with reversible amidine capture site.',
    ),
    # ── Guanidine + pyridine (metal-assisted capture) ────────────────────────
    (
        '[1*]NC(=N)N',
        '[2*]c1ccncc1',
        'guanidine–pyridine',
        'Pyridine for metal coordination; guanidine for direct CO2 capture.',
    ),
    # ── Guanidine + morpholine (aqueous-compatible) ───────────────────────────
    (
        '[1*]NC(=N)N',
        '[2*]N1CCOCC1',
        'guanidine–morpholine',
        'Morpholine adds water solubility; guanidine provides basicity.',
    ),
    # ── TMG + piperazine (bis-N, flexible) ───────────────────────────────────
    (
        '[1*]N(C)C(=N)N(C)C',
        '[2*]N1CCNCC1',
        'TMG–piperazine',
        'Piperazine second N extends capture capacity.',
    ),
    # ── Amidine + phenol (switchable ionic-liquid inspired) ──────────────────
    (
        '[1*]N1CCCC=N1',
        '[2*]c1ccc(O)cc1',
        'amidine–phenol (switchable IL)',
        'Phenol enables proton transfer; CO2 switches ionic state.',
    ),
]


# ─── Molecular Property Filters ──────────────────────────────────────────────

def compute_properties(smiles: str) -> dict | None:
    """Compute RDKit properties relevant for CO2 capture ligands."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return {
            'smiles':    smiles,
            'mw':        round(Descriptors.MolWt(mol), 2),
            'logp':      round(Descriptors.MolLogP(mol), 2),
            'hbd':       rdMolDescriptors.CalcNumHBD(mol),
            'hba':       rdMolDescriptors.CalcNumHBA(mol),
            'tpsa':      round(rdMolDescriptors.CalcTPSA(mol), 2),
            'rotbonds':  rdMolDescriptors.CalcNumRotatableBonds(mol),
            'n_rings':   rdMolDescriptors.CalcNumRings(mol),
            'n_arom':    rdMolDescriptors.CalcNumAromaticRings(mol),
            'qed':       round(QED.qed(mol), 3),
            'n_atoms':   mol.GetNumHeavyAtoms(),
        }
    except Exception:
        return None


def passes_co2_capture_filter(p: dict) -> bool:
    """
    Heuristic filter for carbon-capture-suitable linker molecules.

    Criteria (adjustable via CLI flags):
      MW    150–900 Da   – small enough for solubility, large enough for bidentate
      HBD   ≥ 1          – at least one donor for CO2 binding (N-H or O-H)
      HBA   ≥ 2          – multiple N/O acceptors for CO2 coordination
      logP  ≤ 4          – moderate hydrophilicity for aqueous or mixed-solvent use
      TPSA  ≥ 40 Å²      – polar surface area consistent with N-rich superbase
    """
    return (
        150   <= p['mw']   <= 900
        and p['hbd']  >= 1
        and p['hba']  >= 2
        and p['logp'] <= 4.0
        and p['tpsa'] >= 40.0
    )


# ─── Generation Pipeline ─────────────────────────────────────────────────────

def run(
    checkpoint:    str,
    num_samples:   int   = 20,
    randomness:    float = 3.0,
    gamma:         float = 0.3,
    softmax_temp:  float = 1.2,
    output_csv:    str   = None,
    use_onestep:   bool  = False,
    pairs_subset:  list  = None,   # None = all pairs
):
    from genmol.sampler import Sampler

    banner = (
        "\n" + "=" * 64 + "\n"
        "  碳捕集超级碱配体 Linker 生成\n"
        "  Carbon Capture Super-Base Ligand Linker Generation\n"
        + "=" * 64
    )
    print(banner)
    print(f"  Checkpoint  : {checkpoint}")
    print(f"  Samples/pair: {num_samples}")
    print(f"  Randomness  : {randomness}")
    print(f"  Gamma (CFG) : {gamma}")
    print(f"  Temp        : {softmax_temp}")
    print(f"  Mode        : {'one-step' if use_onestep else 'two-step (recommended)'}")
    print("=" * 64 + "\n")

    if not os.path.isfile(checkpoint):
        sys.exit(
            f"[ERROR] Checkpoint not found: {checkpoint}\n"
            "Download it with:\n"
            "  curl -L 'https://api.ngc.nvidia.com/v2/resources/org/nvidia/"
            "team/clara/genmol_v1/1.0/files?redirect=true&path=model.ckpt' "
            "-o model.ckpt"
        )

    print("Loading GenMol model …")
    sampler = Sampler(checkpoint)
    print("Model loaded.\n")

    pairs = SUPERBASE_PAIRS
    if pairs_subset:
        pairs = [p for p in pairs if p[2] in pairs_subset]

    all_results = []

    for frag_a, frag_b, description, notes in pairs:
        fragment_input = f'{frag_a}.{frag_b}'
        print(f"{'─'*64}")
        print(f"[Pair] {description}")
        print(f"  Frag A : {frag_a}")
        print(f"  Frag B : {frag_b}")
        print(f"  Notes  : {notes}")

        try:
            if use_onestep:
                raw = sampler.fragment_linking_onestep(
                    fragment_input,
                    num_samples=num_samples,
                    softmax_temp=softmax_temp,
                    randomness=randomness,
                    gamma=gamma,
                )
            else:
                raw = sampler.fragment_linking(
                    fragment_input,
                    num_samples=num_samples,
                    softmax_temp=softmax_temp,
                    randomness=randomness,
                    gamma=gamma,
                )
        except Exception as exc:
            print(f"  [ERROR] Generation failed: {exc}")
            continue

        print(f"  Generated (raw) : {len(raw)} molecules")

        # Deduplicate, compute properties, filter
        filtered = []
        seen = set()
        for smi in raw:
            if smi in seen:
                continue
            seen.add(smi)
            props = compute_properties(smi)
            if props and passes_co2_capture_filter(props):
                props.update({
                    'pair_name': description,
                    'frag_a':    frag_a,
                    'frag_b':    frag_b,
                    'notes':     notes,
                })
                filtered.append(props)

        print(f"  After filter    : {len(filtered)} molecules")

        if filtered:
            filtered.sort(key=lambda x: (x['qed'], -x['logp']), reverse=True)
            print("  Top candidates (by QED):")
            for i, p in enumerate(filtered[:5], 1):
                print(
                    f"    {i}. {p['smiles']}\n"
                    f"       MW={p['mw']}, logP={p['logp']}, "
                    f"HBD={p['hbd']}, HBA={p['hba']}, "
                    f"TPSA={p['tpsa']}, QED={p['qed']}"
                )
        print()
        all_results.extend(filtered)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("=" * 64)
    print(f"  Total molecules passing CO2-capture filter: {len(all_results)}")

    if not all_results:
        print(
            "\n  Tip: try --num-samples 50 --randomness 4 to increase diversity,\n"
            "  or relax the property filter in passes_co2_capture_filter()."
        )
        print("=" * 64)
        return []

    # ── Save CSV ──────────────────────────────────────────────────────────────
    if output_csv is None:
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_csv = f'carbon_capture_linkers_{ts}.csv'

    fieldnames = [
        'smiles', 'pair_name', 'frag_a', 'frag_b',
        'mw', 'logp', 'hbd', 'hba', 'tpsa', 'rotbonds',
        'n_rings', 'n_arom', 'qed', 'n_atoms', 'notes',
    ]
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    print(f"  Results saved to : {output_csv}")
    print("=" * 64 + "\n")
    return all_results


# ─── CLI ─────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            '碳捕集超级碱配体 Linker 生成 | '
            'Carbon Capture Super-Base Ligand Linker Generation'
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--checkpoint', '-c', default='./model.ckpt',
        help='Path to GenMol model checkpoint (.ckpt)',
    )
    parser.add_argument(
        '--num-samples', '-n', type=int, default=20,
        help='Number of molecules to generate per fragment pair',
    )
    parser.add_argument(
        '--randomness', '-r', type=float, default=3.0,
        help='Sampling randomness – higher values increase structural diversity',
    )
    parser.add_argument(
        '--gamma', '-g', type=float, default=0.3,
        help='Classifier-free guidance strength [0, 1] – constrains substructure fidelity',
    )
    parser.add_argument(
        '--softmax-temp', '-t', type=float, default=1.2,
        help='Softmax temperature for token sampling',
    )
    parser.add_argument(
        '--output', '-o', default=None,
        help='Output CSV file path (auto-named with timestamp if omitted)',
    )
    parser.add_argument(
        '--one-step', action='store_true',
        help='Use one-step linker design (faster but less fragment-accurate)',
    )
    parser.add_argument(
        '--list-pairs', action='store_true',
        help='Print all available super-base fragment pairs and exit',
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.list_pairs:
        print("\nAvailable super-base fragment pairs:")
        print("─" * 60)
        for i, (fa, fb, desc, notes) in enumerate(SUPERBASE_PAIRS, 1):
            print(f"  [{i:2d}] {desc}")
            print(f"       A: {fa}")
            print(f"       B: {fb}")
            print(f"       {notes}")
        print()
        return

    run(
        checkpoint=args.checkpoint,
        num_samples=args.num_samples,
        randomness=args.randomness,
        gamma=args.gamma,
        softmax_temp=args.softmax_temp,
        output_csv=args.output,
        use_onestep=args.one_step,
    )


if __name__ == '__main__':
    main()
