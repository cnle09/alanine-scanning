"""
Enhanced alanine scanning with improved simplified scoring
"""

import numpy as np
from pathlib import Path
from Bio import PDB
from collections import defaultdict

# Try to import PyRosetta
try:
    import pyrosetta
    from pyrosetta import Pose
    from pyrosetta.rosetta.protocols.relax import FastRelax
    from pyrosetta.toolbox import mutate_residue
    PYROSETTA_AVAILABLE = True
except ImportError:
    PYROSETTA_AVAILABLE = False
    pyrosetta = None


class AlanineScanner:
    """Perform computational alanine scanning using PyRosetta or simplified scoring"""
    
    def __init__(self, config=None):
        """
        Initialize alanine scanner
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.score_function_name = self.config.get('score_function', 'ref2015')
        self.n_replicates = self.config.get('n_replicates', 3)
        self.relax_before = self.config.get('relax_before_mutation', False)
        self.relax_cycles = self.config.get('relax_cycles', 3)
        
        # Initialize PyRosetta
        self._init_pyrosetta()
        
        # Results storage
        self.results = []
    
    def _init_pyrosetta(self):
        """Initialize PyRosetta with appropriate settings"""
        if not PYROSETTA_AVAILABLE:
            print("⚠️  PyRosetta not available - using enhanced simplified scoring")
            self.pyrosetta = None
            self.scorefxn = None
            return
        
        try:
            # Initialize with clean settings
            init_options = '-mute all -ignore_unrecognized_res -ignore_zero_occupancy false'
            
            pyrosetta.init(init_options)
            
            self.pyrosetta = pyrosetta
            self.scorefxn = pyrosetta.create_score_function(self.score_function_name)
            
            print(f"✓ PyRosetta initialized with {self.score_function_name}")
            
        except Exception as e:
            print(f"⚠️  PyRosetta initialization failed: {e}")
            print("   Falling back to enhanced simplified scoring")
            self.pyrosetta = None
            self.scorefxn = None
    
    def scan_interface(self, pdb_file, interface_residues, 
                      chain_ids, output_dir=None):
        """
        Perform alanine scanning on interface residues
        
        Args:
            pdb_file: Path to PDB file
            interface_residues: List of residue dictionaries from InterfaceAnalyzer
            chain_ids: Chain ID(s) to scan - can be string or list
            output_dir: Output directory for results
        
        Returns:
            List of hotspot dictionaries sorted by ddG
        """
        if not self.pyrosetta:
            return self._simplified_scanning(pdb_file, interface_residues, chain_ids, output_dir)
        
        return self._pyrosetta_scanning(pdb_file, interface_residues, chain_ids, output_dir)
    
    def _pyrosetta_scanning(self, pdb_file, interface_residues, chain_ids, output_dir=None):
        """Perform scanning using PyRosetta"""
        print(f"\nPerforming PyRosetta alanine scanning on {len(interface_residues)} residues...")
        
        # Load structure
        try:
            pose = self.pyrosetta.pose_from_pdb(str(pdb_file))
            print(f"Loaded structure: {pose.total_residue()} residues")
        except Exception as e:
            print(f"Error loading PDB with PyRosetta: {e}")
            return self._simplified_scanning(pdb_file, interface_residues, chain_ids, output_dir)
        
        # Optional: Relax structure first
        if self.relax_before:
            print("  Relaxing structure...")
            try:
                relax = FastRelax()
                relax.set_scorefxn(self.scorefxn)
                relax.max_iter(self.relax_cycles)
                relax.apply(pose)
            except Exception as e:
                print(f"  Warning: Relaxation failed: {e}")
        
        # Score wild-type
        wt_score = self.scorefxn(pose)
        print(f"  Wild-type score: {wt_score:.2f}")
        
        # Scan each residue
        hotspots = []
        
        for res_info in interface_residues:
            res_num = res_info['number']
            res_name = res_info['name']
            res_code = res_info['code']
            chain_id = res_info.get('chain_id', 'A')
            
            # Skip if already alanine
            if res_code == 'A':
                print(f"  {res_code}{res_num}:{chain_id}: Already alanine, skipping")
                continue
            
            print(f"  Scanning {res_code}{res_num}:{chain_id}...", end=' ')
            
            try:
                # Get Rosetta residue number
                pdb_info = pose.pdb_info()
                rosetta_res_num = pdb_info.pdb2pose(chain_id, res_num)
                
                if rosetta_res_num == 0:
                    print(f"Warning: Could not find residue in pose")
                    continue
                
                # Perform multiple replicates
                ddG_values = []
                
                for rep in range(self.n_replicates):
                    # Create mutant
                    mutant_pose = Pose(pose)
                    
                    # Mutate to alanine
                    mutate_residue(mutant_pose, rosetta_res_num, 'A', 
                                 pack_radius=8.0, pack_scorefxn=self.scorefxn)
                    
                    # Optional: Relax mutant
                    if self.relax_before:
                        try:
                            relax = FastRelax()
                            relax.set_scorefxn(self.scorefxn)
                            relax.max_iter(self.relax_cycles)
                            relax.apply(mutant_pose)
                        except:
                            pass
                    
                    # Score mutant
                    mut_score = self.scorefxn(mutant_pose)
                    
                    # Calculate ddG
                    ddG = mut_score - wt_score
                    ddG_values.append(ddG)
                
                # Average over replicates
                avg_ddG = np.mean(ddG_values)
                std_ddG = np.std(ddG_values)
                
                print(f"ΔΔG = {avg_ddG:.2f} ± {std_ddG:.2f}")
                
                hotspots.append({
                    'residue_number': res_num,
                    'residue_name': res_name,
                    'residue_code': res_code,
                    'chain_id': chain_id,
                    'ddG': avg_ddG,
                    'ddG_std': std_ddG,
                    'is_hotspot': avg_ddG > 1.0
                })
                
            except Exception as e:
                print(f"Error: {e}")
                continue
        
        # Sort by ddG
        hotspots.sort(key=lambda x: x['ddG'], reverse=True)
        self.results = hotspots
        
        # Save results
        if output_dir:
            self._save_results(hotspots, output_dir)
        
        # Print summary
        self._print_summary(hotspots)
        
        return hotspots
    
    def _simplified_scanning(self, pdb_file, interface_residues, chain_ids, output_dir=None):
        """
        Enhanced simplified alanine scanning without PyRosetta
        Uses improved contact-based and property-based scoring
        """
        print("Using enhanced contact-based scoring...")
        
        parser = PDB.PDBParser(QUIET=True)
        
        try:
            structure = parser.get_structure('complex', str(pdb_file))
            model = structure[0]
        except Exception as e:
            print(f"Error loading PDB: {e}")
            return []
        
        # Parse chain IDs
        if isinstance(chain_ids, str):
            if ',' in chain_ids:
                chain_ids = [c.strip() for c in chain_ids.split(',')]
            else:
                chain_ids = [chain_ids]
        
        # Get ligand and receptor chains
        ligand_chains = []
        for chain_id in chain_ids:
            if chain_id in model:
                ligand_chains.append(model[chain_id])
        
        if not ligand_chains:
            print("Error: No valid ligand chains found")
            return []
        
        ligand_chain_ids = set(chain_ids)
        receptor_chains = [c for c in model if c.id not in ligand_chain_ids]
        
        hotspots = []
        
        for res_info in interface_residues:
            res_num = res_info['number']
            res_name = res_info['name']
            res_code = res_info['code']
            chain_id = res_info.get('chain_id', chain_ids[0] if chain_ids else 'A')
            
            if res_code == 'A':
                continue
            
            try:
                # Find the residue
                residue = None
                for lig_chain in ligand_chains:
                    if lig_chain.id == chain_id:
                        for res in lig_chain:
                            if res.id[1] == res_num:
                                residue = res
                                break
                        if residue:
                            break
                
                if residue is None:
                    print(f"Warning: Could not find residue {res_code}{res_num}:{chain_id}")
                    continue
                
                # Calculate enhanced importance score
                score = self._calculate_enhanced_importance(
                    residue, receptor_chains, res_code
                )
                
                # Scale to approximate ddG (calibrated based on typical hotspot values)
                ddG = score * 0.4  # Scaling factor
                
                hotspots.append({
                    'residue_number': res_num,
                    'residue_name': res_name,
                    'residue_code': res_code,
                    'chain_id': chain_id,
                    'ddG': ddG,
                    'ddG_std': 0.0,
                    'is_hotspot': ddG > 1.0
                })
                
                print(f"  {res_code}{res_num}:{chain_id}: ΔΔG ≈ {ddG:.2f}")
                
            except Exception as e:
                print(f"  Error processing {res_code}{res_num}:{chain_id}: {e}")
                continue
        
        hotspots.sort(key=lambda x: x['ddG'], reverse=True)
        self.results = hotspots
        
        # Save results
        if output_dir and hotspots:
            self._save_results(hotspots, output_dir)
        
        # Print summary
        self._print_summary(hotspots)
        
        return hotspots
    
    def _calculate_enhanced_importance(self, residue, other_chains, res_code):
        """
        Enhanced importance calculation with multiple scoring terms
        """
        # 1. Contact counting with distance bins
        vdw_contacts = 0      # < 4.0 Å (van der Waals)
        hbond_contacts = 0    # 2.5-3.5 Å (potential H-bonds)
        medium_contacts = 0   # 4.0-5.0 Å
        
        for chain in other_chains:
            for other_res in chain:
                if other_res.id[0] != ' ':
                    continue
                
                try:
                    min_dist = float('inf')
                    for atom1 in residue:
                        for atom2 in other_res:
                            try:
                                dist = atom1 - atom2
                                min_dist = min(min_dist, dist)
                            except:
                                continue
                    
                    if min_dist <= 4.0:
                        vdw_contacts += 1
                        if 2.5 <= min_dist <= 3.5:
                            hbond_contacts += 1
                    elif min_dist <= 5.0:
                        medium_contacts += 1
                            
                except Exception:
                    continue
        
        # 2. Residue-specific properties
        # Hydrophobic burial potential
        hydrophobic_score = {
            'W': 5.0, 'F': 4.0, 'Y': 4.0, 'L': 3.5, 'I': 3.5,
            'M': 3.0, 'V': 2.5, 'A': 1.5, 'C': 2.0, 'P': 2.0
        }
        
        # Charged residue interaction potential
        charged_score = {
            'R': 4.0, 'K': 3.5, 'D': 3.5, 'E': 3.5, 'H': 3.0
        }
        
        # Polar residue H-bonding potential
        polar_score = {
            'N': 2.5, 'Q': 2.5, 'S': 2.0, 'T': 2.0, 'Y': 3.0
        }
        
        # Size factor (larger residues generally contribute more)
        size_factor = {
            'W': 1.5, 'F': 1.3, 'Y': 1.3, 'R': 1.4, 'K': 1.3,
            'H': 1.2, 'M': 1.2, 'L': 1.1, 'I': 1.1, 'E': 1.1,
            'Q': 1.1, 'D': 1.0, 'N': 1.0, 'V': 0.9, 'T': 0.9,
            'S': 0.8, 'C': 0.8, 'P': 0.8, 'A': 0.7, 'G': 0.5
        }
        
        # Calculate base score from properties
        property_score = 0
        if res_code in hydrophobic_score:
            property_score = hydrophobic_score[res_code]
        elif res_code in charged_score:
            property_score = charged_score[res_code]
        elif res_code in polar_score:
            property_score = polar_score[res_code]
        else:
            property_score = 1.0
        
        size = size_factor.get(res_code, 1.0)
        
        # 3. Combine scoring terms
        # Weight VDW contacts heavily, H-bonds even more
        contact_score = (vdw_contacts * 1.0 + 
                        hbond_contacts * 2.0 + 
                        medium_contacts * 0.3)
        
        # Final score combines contacts, properties, and size
        final_score = contact_score * property_score * size
        
        return final_score
    
    def _print_summary(self, hotspots):
        """Print scanning summary"""
        print(f"\n✓ Alanine scanning complete")
        print(f"  Hotspots (ΔΔG > 1.0): {sum(1 for h in hotspots if h['is_hotspot'])}")
        print(f"  Moderate (0.5 < ΔΔG < 1.0): {sum(1 for h in hotspots if 0.5 < h['ddG'] < 1.0)}")
        print(f"  Weak (ΔΔG < 0.5): {sum(1 for h in hotspots if h['ddG'] < 0.5)}")
    
    def _save_results(self, hotspots, output_dir):
        """Save alanine scanning results"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        output_file = output_dir / 'alanine_scanning.txt'
        
        with open(output_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("ALANINE SCANNING RESULTS\n")
            f.write("=" * 80 + "\n\n")
            
            if self.pyrosetta:
                f.write(f"Method: PyRosetta\n")
                f.write(f"Score function: {self.score_function_name}\n")
                f.write(f"Replicates per mutation: {self.n_replicates}\n")
                f.write(f"Relaxation: {'Yes' if self.relax_before else 'No'}\n\n")
            else:
                f.write(f"Method: Enhanced contact-based scoring\n\n")
            
            f.write("-" * 80 + "\n")
            f.write(f"{'Rank':<6} {'Residue':<15} {'ΔΔG':<12} {'Std':<10} {'Class':<15}\n")
            f.write("-" * 80 + "\n")
            
            for i, h in enumerate(hotspots, 1):
                res_str = f"{h['residue_code']}{h['residue_number']}:{h.get('chain_id', '?')}"
                
                if h['is_hotspot']:
                    classification = "HOTSPOT"
                elif h['ddG'] > 0.5:
                    classification = "Moderate"
                else:
                    classification = "Weak"
                
                f.write(f"{i:<6} {res_str:<15} {h['ddG']:<12.2f} "
                       f"{h['ddG_std']:<10.2f} {classification:<15}\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("SUMMARY\n")
            f.write("=" * 80 + "\n")
            f.write(f"Total residues scanned: {len(hotspots)}\n")
            f.write(f"Hotspots (ΔΔG > 1.0): {sum(1 for h in hotspots if h['is_hotspot'])}\n")
            f.write(f"Moderate (0.5 < ΔΔG < 1.0): {sum(1 for h in hotspots if 0.5 < h['ddG'] < 1.0)}\n")
            f.write(f"Weak (ΔΔG < 0.5): {sum(1 for h in hotspots if h['ddG'] < 0.5)}\n")
        
        print(f"  Results saved: {output_file}")
    
    def get_hotspots(self, threshold=1.0):
        """
        Get hotspot residues above threshold
        
        Args:
            threshold: ddG threshold for hotspot classification
        
        Returns:
            List of hotspot residues
        """
        return [h for h in self.results if h['ddG'] >= threshold]
