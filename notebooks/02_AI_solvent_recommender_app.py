import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd

# Suppress warnings for clean terminal output
warnings.filterwarnings('ignore')
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

# Rich Library for Modern CLI UI
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich import print as rprint

console = Console()

class SolventRecommender:
    def __init__(self):
        with console.status("[bold cyan]Initializing ML Architectures & Cheminformatics pipelines...", spinner="dots"):
            try:
                self.model = joblib.load("models/best_solubility_model.pkl") 
                self.scaler = joblib.load("saves/scaler_temp.pkl")
                raw_solvent_dict = joblib.load("saves/solvent_smiles_dict.pkl")
                
                self.solvent_dict = {
                    name: smiles for name, smiles in raw_solvent_dict.items() 
                    if smiles is not None and isinstance(smiles, str)
                }
                
                self.fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
            except Exception as e:
                console.print(f"\n[bold red][ERROR] Missing required artifacts: {e}[/bold red]")
                sys.exit(1)

    def generate_features(self, solute_smiles, solvent_smiles, target_temp_k):
        """Generates the exact feature array expected by the ML model."""
        solute_mol = Chem.MolFromSmiles(solute_smiles)
        solvent_mol = Chem.MolFromSmiles(solvent_smiles)
        
        if not solute_mol or not solvent_mol:
            return None
            
        solute_fp = self.fpgen.GetFingerprint(solute_mol)
        solvent_fp = self.fpgen.GetFingerprint(solvent_mol)
        
        solute_arr = self.fpgen.GetFingerprintAsNumPy(solute_mol)
        solvent_arr = self.fpgen.GetFingerprintAsNumPy(solvent_mol)
        
        tanimoto = DataStructs.TanimotoSimilarity(solute_fp, solvent_fp)
        temp_norm = self.scaler.transform([[target_temp_k]])[0][0]
        
        return np.hstack((solute_arr, solvent_arr, [temp_norm, tanimoto]))

    def run(self):
        # UI Header
        console.print("\n")
        header = Panel(
            "[bold white]🧪 AI SOLVENT RECOMMENDER[/bold white]", 
            style="cyan", 
            expand=False
        )
        console.print(header)
        console.print("\n")
        
        # Input Loops
        while True:
            solute_smiles = console.input("[bold white]Enter Solute SMILES string: [/bold white]").strip()
            if Chem.MolFromSmiles(solute_smiles) is not None:
                break
            console.print("[bold red][!] Invalid SMILES structure. Please verify the chemistry and try again.[/bold red]")
            
        while True:
            temp_input = console.input("[bold white]Enter Target Temperature (K) [dim][Default 298.15][/dim]: [/bold white]").strip()
            if not temp_input:
                temp_k = 298.15
                break
            try:
                temp_k = float(temp_input)
                if 243.15 <= temp_k <= 403.15:
                    break
                console.print("[bold yellow][!] Warning: Thermodynamic model is strictly optimized for 243.15 K to 403.15 K.[/bold yellow]")
            except ValueError:
                console.print("[bold red][!] Please enter a valid numerical temperature.[/bold red]")

        console.print("\n")
        results = []
        
        # Smooth Progress Bar UI
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(style="cyan", complete_style="green"),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console
        ) as progress:
            
            task = progress.add_task("[cyan]Screening solvent database...", total=len(self.solvent_dict))
            
            for solvent_name, solvent_smiles in self.solvent_dict.items():
                features = self.generate_features(solute_smiles, solvent_smiles, temp_k)
                
                if features is not None:
                    pred_solubility = self.model.predict([features])[0]
                    results.append({
                        "Solvent": solvent_name.title(),
                        "SMILES": solvent_smiles,
                        "Predicted_Solubility": float(pred_solubility)
                    })
                
                progress.advance(task)
        
        # Process Results
        if not results:
            console.print("[bold red][!] Failed to generate predictive matrix.[/bold red]")
            return
            
        df_res = pd.DataFrame(results)
        top_5 = df_res.sort_values(by="Predicted_Solubility", ascending=False).head(5)
        
        # Output Table Construction
        console.print("\n")
        table = Table(title=f"Top 5 Recommended Solvents @ {temp_k} K", header_style="bold cyan", border_style="cyan")
        
        table.add_column("Rank", justify="center", style="dim", width=6)
        table.add_column("Solvent Name", style="white", width=25)
        table.add_column("Predicted Solubility", justify="right", style="green", width=22)
        table.add_column("SMILES", style="dim", width=25)
        
        for i, (_, row) in enumerate(top_5.iterrows(), 1):
            table.add_row(
                str(i),
                row['Solvent'],
                f"{row['Predicted_Solubility']:.4f} mol/L",
                row['SMILES']
            )
            
        console.print(table)
        console.print("\n")

if __name__ == "__main__":
    app = SolventRecommender()
    app.run()