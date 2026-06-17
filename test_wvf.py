from wavefunction import AtomConfig, MoleculeConfig, run

def main():
    # =========================================================================
    # Example 1: H2 Molecule (Diatomic)
    # Both H atoms placed on the z-axis at -0.7 and +0.7 Bohr.
    # Ground state spin configuration: 1 alpha, 1 beta electron.
    # =========================================================================
    print("--- Setting up H2 Molecule Simulation ---")
    h2_config = MoleculeConfig(
        name='H2',
        atoms=[('H', -0.7), ('H', 0.7)],
        electrons=(1, 1),
        batch_size=1024,
        pretrain_iterations=200,
        optim_iterations=500
    )
    # This will train FermiNet and generate 'H2_wavefunction.png'
    run(h2_config)


    # =========================================================================
    # Example 2: Carbon Atom at the Origin
    # Standard AtomConfig automatically sets the center to (0, 0, 0) 
    # and handles standard ground-state electron splits (4 alpha, 2 beta).
    # =========================================================================
    print("\n--- Setting up Carbon Atom Simulation ---")
    carbon_config = AtomConfig(
        symbol='C',
        batch_size=1024,
        pretrain_iterations=200,
        optim_iterations=500
    )
    # This will train FermiNet and generate 'C_wavefunction.png'
    run(carbon_config)

if __name__ == '__main__':
    main()
