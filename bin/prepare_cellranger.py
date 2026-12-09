#!/usr/bin/env python3
"""
CellRanger FASTQ Preparation Module for the scforge-release upstream workflow

Renames and organizes FASTQ files to match CellRanger naming conventions:
{Sample}_S1_L001_{R1,R2,I1}_001.fastq.gz

Handles:
- Single-end data (R1 only)
- Paired-end data (R1, R2)
- Three-file data with index (R1, R2, I1)
"""

import math
import os
import sys
import json
import gzip
import shutil
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_average_read_length(fastq_path: str, sample_size: int = 100) -> float:
    """
    Get average read length from first N reads.
    See analyze_read_structure for detailed analysis.
    """
    result = analyze_read_structure(fastq_path, sample_size)
    return result['avg']


def analyze_read_structure(fastq_path: str, sample_size: int = 1000) -> Dict:
    """
    Analyze read structure with detailed statistics.

    Args:
        fastq_path: Path to FASTQ file (gzipped or plain)
        sample_size: Number of reads to sample (default: 1000)

    Returns:
        Dict with keys: avg, min, max, median, sampled_reads,
        min_window_entropy_after_28 (lowest mean Shannon entropy of any
        8bp window starting at pos >= 26 within sampled reads, in bits;
        None if reads are too short).

        The min-window-entropy metric distinguishes:
          - long-R1 10x v3: poly-T padding after pos 28 → window entropy ~0
          - long-R1 10x v2: fixed linker (e.g. TCTTATAT) at pos 26-35 → window entropy ~0
          - true bulk paired-end: random cDNA → window entropy ~2.0
        Any structural region in the read produces at least one low-entropy
        window; bulk cDNA stays near 2.0 bits across all windows.
    """
    opener = gzip.open if fastq_path.endswith('.gz') else open
    mode = 'rt' if fastq_path.endswith('.gz') else 'r'

    SCAN_START = 26  # earliest pos to consider (after v2 barcode+UMI)
    SCAN_END = 60    # exclusive; covers v3 poly-T region and beyond
    WINDOW = 8       # sliding window width
    n_positions = SCAN_END - SCAN_START
    pos_counts: List[Dict[str, int]] = [
        {'A': 0, 'C': 0, 'G': 0, 'T': 0, 'N': 0} for _ in range(n_positions)
    ]

    lengths = []
    try:
        with opener(fastq_path, mode) as f:
            for _ in range(sample_size):
                header = f.readline()
                if not header:
                    break
                sequence = f.readline().strip()
                f.readline()  # plus
                f.readline()  # quality
                if sequence:
                    lengths.append(len(sequence))
                    for i in range(SCAN_START, min(SCAN_END, len(sequence))):
                        b = sequence[i].upper()
                        if b in pos_counts[i - SCAN_START]:
                            pos_counts[i - SCAN_START][b] += 1
                        else:
                            pos_counts[i - SCAN_START]['N'] += 1

        if not lengths:
            return {'avg': 0, 'min': 0, 'max': 0, 'median': 0,
                    'sampled_reads': 0, 'min_window_entropy_after_28': None}

        sorted_lengths = sorted(lengths)
        median_idx = len(sorted_lengths) // 2
        median = sorted_lengths[median_idx] if sorted_lengths else 0

        # Per-position Shannon entropy on A/C/G/T (N excluded). Positions
        # with <50 valid reads are marked None and skipped.
        per_pos_entropy: List[Optional[float]] = []
        for counts in pos_counts:
            acgt_total = counts['A'] + counts['C'] + counts['G'] + counts['T']
            if acgt_total < 50:
                per_pos_entropy.append(None)
                continue
            h = 0.0
            for base in ('A', 'C', 'G', 'T'):
                p = counts[base] / acgt_total
                if p > 0:
                    h -= p * math.log2(p)
            per_pos_entropy.append(h)

        # Slide an 8bp window across per_pos_entropy and find the lowest
        # mean entropy of any fully-covered window.
        min_window_entropy: Optional[float] = None
        for start in range(0, n_positions - WINDOW + 1):
            window_vals = per_pos_entropy[start:start + WINDOW]
            if any(v is None for v in window_vals):
                continue
            m = sum(window_vals) / WINDOW  # type: ignore[arg-type]
            if min_window_entropy is None or m < min_window_entropy:
                min_window_entropy = m

        return {
            'avg': sum(lengths) / len(lengths),
            'min': min(lengths),
            'max': max(lengths),
            'median': median,
            'sampled_reads': len(lengths),
            'min_window_entropy_after_28': min_window_entropy,
        }
    except Exception as e:
        logger.warning(f"Could not analyze read structure for {fastq_path}: {e}")
        return {'avg': 0, 'min': 0, 'max': 0, 'median': 0,
                'sampled_reads': 0, 'min_window_entropy_after_28': None}


def scan_all_read_structures(fastq_paths: List[str]) -> Dict[str, Dict]:
    """
    Scan all input files to get their read structures before classification.
    
    Args:
        fastq_paths: List of FASTQ file paths
        
    Returns:
        Dict mapping filepath to read structure dict
    """
    structures = {}
    for fpath in fastq_paths:
        logger.info(f"Analyzing read structure: {os.path.basename(fpath)}")
        structures[fpath] = analyze_read_structure(fpath)
        logger.debug(f"  {os.path.basename(fpath)}: avg={structures[fpath]['avg']:.1f}bp, "
                    f"min={structures[fpath]['min']}bp, max={structures[fpath]['max']}bp")
    return structures


def classify_fastq_files(fastq_paths: List[str], 
                         valid_r1_min: int = 24,
                         valid_r1_max: int = 35,
                         auto_correct: bool = True) -> Dict:
    """
    Enhanced classification with 10x structure validation.
    
    Steps:
    1. Scan all files to get read structures
    2. Initial classification by naming
    3. Validate assignments against 10x expectations
    4. Auto-correct if enabled (swap R1/R2, reassign index)
    5. Generate warnings for non-10x data
    
    Args:
        fastq_paths: List of FASTQ file paths
        valid_r1_min: Minimum valid R1 length for 10x (default: 24)
        valid_r1_max: Maximum valid R1 length for 10x (default: 35)
        auto_correct: Enable automatic correction (default: True)
    
    Returns:
        Enhanced dict with keys: R1, R2, I1, validation_info, warnings
    """
    result = {
        'R1': None, 
        'R2': None, 
        'I1': None,
        'validation_passed': False,
        'is_bulk_rnaseq': False,
        'swapped_r1_r2': False,
        'warnings': [],
        'read_lengths': {}
    }
    
    if len(fastq_paths) == 0:
        return result
    
    # Step 1: Scan all files to get read structures
    logger.info("Scanning read structures for all input files...")
    file_structures = scan_all_read_structures(fastq_paths)
    
    if len(fastq_paths) == 1:
        result['R1'] = fastq_paths[0]
        result['read_lengths']['R1'] = file_structures[fastq_paths[0]]['avg']
        return result
    
    # Step 2: Initial classification by naming convention
    unclassified = []
    for fpath in fastq_paths:
        fname = os.path.basename(fpath)
        
        # Check for explicit read markers
        if '_R1_' in fname or '_R1.' in fname:
            result['R1'] = fpath
        elif '_R2_' in fname or '_R2.' in fname:
            result['R2'] = fpath
        elif '_I1_' in fname or '_I1.' in fname or '_I2_' in fname:
            result['I1'] = fpath
        elif '_1.fastq' in fname or fname.endswith('_1.fastq.gz'):
            # Eagerly assign as I1 if read length indicates a sequencing index
            avg_len = file_structures[fpath]['avg']
            if avg_len < 20 and result['I1'] is None:
                result['I1'] = fpath
            elif result['R1'] is None:
                result['R1'] = fpath
            else:
                unclassified.append(fpath)
        elif '_2.fastq' in fname or fname.endswith('_2.fastq.gz'):
            avg_len = file_structures[fpath]['avg']
            if avg_len < 20 and result['I1'] is None:
                result['I1'] = fpath
            elif result['R1'] is None:
                # _1 was promoted to I1, so _2 becomes R1
                result['R1'] = fpath
            elif result['R2'] is None:
                result['R2'] = fpath
            else:
                unclassified.append(fpath)
        elif '_3.fastq' in fname or fname.endswith('_3.fastq.gz'):
            # Eagerly assign as I1 if read length indicates a sequencing index
            avg_len = file_structures[fpath]['avg']
            if avg_len < 20 and result['I1'] is None:
                result['I1'] = fpath
            else:
                unclassified.append(fpath)
        else:
            unclassified.append(fpath)
    
    # Handle unclassified files using read length
    if unclassified:
        # If we have 3 files total and one unclassified, it's likely index
        if len(fastq_paths) == 3 and len(unclassified) == 1:
            # Check read length - index reads are typically short (8-16bp)
            avg_len = file_structures[unclassified[0]]['avg']
            if avg_len < 30:  # Likely index read
                result['I1'] = unclassified[0]
            else:
                # Not an index - might be an additional biological read
                logger.warning(f"Third file has long reads ({avg_len}bp), treating as extra")
                result['warnings'].append(f"Third file has long reads ({avg_len:.1f}bp)")
        
        # If 2 files both unclassified, sort and assign as R1/R2
        elif len(unclassified) == 2 and result['R1'] is None and result['R2'] is None:
            sorted_files = sorted(unclassified)
            result['R1'] = sorted_files[0]
            result['R2'] = sorted_files[1]
        
        # If 3 files all unclassified, use read length to find index
        elif len(unclassified) == 3:
            file_lengths = [(f, file_structures[f]['avg']) for f in unclassified]
            file_lengths.sort(key=lambda x: x[1])
            
            if file_lengths[0][1] < 30:  # Shortest is likely index
                result['I1'] = file_lengths[0][0]
                remaining = sorted([f for f, _ in file_lengths[1:]])
                result['R1'] = remaining[0]
                result['R2'] = remaining[1]
            else:
                # No clear index, just assign by name
                sorted_files = sorted(unclassified)
                result['R1'] = sorted_files[0]
                result['R2'] = sorted_files[1]
    
    # Step 3: Validate and auto-correct assignments
    if result['R1'] and result['R2'] and auto_correct:
        r1_length = file_structures[result['R1']]['avg']
        r2_length = file_structures[result['R2']]['avg']
        
        result['read_lengths']['R1'] = r1_length
        result['read_lengths']['R2'] = r2_length
        
        # Case 1: R1 is long, R2 is short → SWAP
        if r1_length > valid_r1_max and valid_r1_min <= r2_length <= valid_r1_max:
            warning = f"Swapping R1 ↔ R2 (R1={r1_length:.1f}bp, R2={r2_length:.1f}bp)"
            logger.warning(warning)
            result['warnings'].append(warning)
            result['R1'], result['R2'] = result['R2'], result['R1']
            result['swapped_r1_r2'] = True
            result['read_lengths']['R1'] = r2_length
            result['read_lengths']['R2'] = r1_length
            result['validation_passed'] = True
        
        # Case 2: R1 is very short (likely index) → reassign
        elif r1_length < 20:
            warning = f"R1 too short ({r1_length:.1f}bp), treating as index"
            logger.warning(warning)
            result['warnings'].append(warning)
            result['I1'] = result['R1']
            result['R1'] = result['R2']
            result['R2'] = None
            result['read_lengths']['I1'] = r1_length
            result['read_lengths']['R1'] = r2_length
            result['read_lengths'].pop('R2', None)
            # Check if new R1 is valid
            if valid_r1_min <= r2_length <= valid_r1_max:
                result['validation_passed'] = True
        
        # Case 3: Both long. This is either (a) true bulk paired-end RNA-seq, or
        # (b) long-R1 10x where R1 was sequenced past 28bp (barcode+UMI in first
        # 28bp, then poly-T padding for v3 or a fixed linker for v2 like
        # TCTTATAT). Length alone cannot distinguish — use the
        # minimum 8bp-window entropy after pos 26 on each read: any structural
        # region (poly-T or fixed linker) produces a low-entropy window; true
        # bulk random cDNA stays near 2.0 bits across all windows. Also catches
        # the flipped-upload case where the barcode-padding read landed in the
        # _2 file by name.
        elif r1_length > valid_r1_max and r2_length > valid_r1_max:
            LONG_R1_ENTROPY_MAX = 1.0  # structural region < 1.0, random cDNA ~ 2.0
            r1_min_ent = file_structures[result['R1']].get('min_window_entropy_after_28')
            r2_min_ent = file_structures[result['R2']].get('min_window_entropy_after_28')

            def _is_struct(e: Optional[float]) -> bool:
                return e is not None and e < LONG_R1_ENTROPY_MAX

            r1_struct = _is_struct(r1_min_ent)
            r2_struct = _is_struct(r2_min_ent)
            r1_str = f"{r1_min_ent:.2f}" if r1_min_ent is not None else "n/a"
            r2_str = f"{r2_min_ent:.2f}" if r2_min_ent is not None else "n/a"

            if r1_struct and not r2_struct:
                msg = (f"Long-R1 10x detected (R1={r1_length:.1f}bp, R2={r2_length:.1f}bp; "
                       f"min 8bp-window entropy R1={r1_str}, R2={r2_str} bits). "
                       f"Barcode+UMI in first 28bp of R1; rest is padding/linker.")
                logger.info(msg)
                result['warnings'].append(msg)
                result['long_r1_10x'] = True
                result['validation_passed'] = True
            elif r2_struct and not r1_struct:
                msg = (f"Long-R1 10x with flipped upload — swapping R1↔R2 "
                       f"(R1={r1_length:.1f}bp, R2={r2_length:.1f}bp; "
                       f"min 8bp-window entropy R1={r1_str}, R2={r2_str} bits). "
                       f"R2 file contains the barcode+UMI structural signal.")
                logger.warning(msg)
                result['warnings'].append(msg)
                result['R1'], result['R2'] = result['R2'], result['R1']
                result['swapped_r1_r2'] = True
                result['read_lengths']['R1'] = r2_length
                result['read_lengths']['R2'] = r1_length
                result['long_r1_10x'] = True
                result['validation_passed'] = True
            elif r1_struct and r2_struct:
                # Both reads structural — unusual; keep current orientation but flag
                msg = (f"Both reads show structural signal "
                       f"(R1 entropy={r1_str}, R2 entropy={r2_str} bits) — "
                       f"keeping current orientation, treating as long-R1 10x.")
                logger.warning(msg)
                result['warnings'].append(msg)
                result['long_r1_10x'] = True
                result['validation_passed'] = True
            else:
                warning = (f"Both reads long (R1={r1_length:.1f}bp, R2={r2_length:.1f}bp; "
                           f"min 8bp-window entropy R1={r1_str}, R2={r2_str} bits) "
                           f"- not 10x format")
                logger.error(warning)
                result['is_bulk_rnaseq'] = True
                result['warnings'].append(warning)
                result['validation_passed'] = False
        
        # Case 4: R1 correct range
        elif valid_r1_min <= r1_length <= valid_r1_max:
            result['validation_passed'] = True
            logger.info(f"Classification validated: R1={r1_length:.1f}bp, R2={r2_length:.1f}bp")
        else:
            warning = f"R1 length {r1_length:.1f}bp outside expected 10x range [{valid_r1_min},{valid_r1_max}]"
            logger.warning(warning)
            result['warnings'].append(warning)
    
    elif result['R1'] and not result['R2']:
        # Single-end data
        r1_length = file_structures[result['R1']]['avg']
        result['read_lengths']['R1'] = r1_length
        if valid_r1_min <= r1_length <= valid_r1_max:
            result['validation_passed'] = True
        else:
            warning = f"Single-end R1 length {r1_length:.1f}bp outside expected 10x range [{valid_r1_min},{valid_r1_max}]"
            logger.warning(warning)
            result['warnings'].append(warning)
    
    # =============================================================================
    # FINAL PASS: Handle 3+ file formats (R1 + R2 + I1[+ I2])
    # This runs AFTER all auto-corrections to catch any unassigned files.
    # 4-file inputs occur for dual-index 10x ([I1=8, I2=8, R1=26, R2=151] from
    # fasterq-dump --split-files); role assignment is purely by read length, so
    # the extra index file is simply ignored once R1/R2/I1 are identified.
    # =============================================================================
    if len(fastq_paths) >= 3:
        # Get currently assigned files
        assigned_files = set()
        for key in ['R1', 'R2', 'I1']:
            if result.get(key):
                assigned_files.add(result[key])

        # Find unassigned files
        unassigned = [f for f in fastq_paths if f not in assigned_files]

        if unassigned:
            logger.info(f"{len(fastq_paths)}-file format detected with {len(unassigned)} unassigned file(s)")

            # Build file-to-length mapping for ALL files
            all_files_with_lengths = [(f, file_structures[f]['avg']) for f in fastq_paths]
            all_files_with_lengths.sort(key=lambda x: x[1])  # Sort by length

            # Expected pattern: shortest=I1 (<20bp), R1 in [24,35], longest=R2 (>50bp).
            # Index by position so this holds for 3 OR 4+ files (longest = last).
            shortest_file, shortest_len = all_files_with_lengths[0]
            middle_file, middle_len = all_files_with_lengths[1]
            longest_file, longest_len = all_files_with_lengths[-1]
            
            # Classify by length characteristics
            expected_i1 = shortest_file if shortest_len < 20 else None
            expected_r1 = None
            expected_r2 = None
            
            # Find R1 (should be 24-35bp)
            for f, length in all_files_with_lengths:
                if valid_r1_min <= length <= valid_r1_max:
                    expected_r1 = f
                    break
            
            # Find R2 (should be longest and >50bp)
            if longest_len > 50:
                expected_r2 = longest_file
            
            # If we can confidently identify all 3 roles, reassign completely
            if expected_i1 and expected_r1 and expected_r2:
                logger.info(f"Reassigning all files by length: I1={shortest_len:.0f}bp, R1={middle_len:.0f}bp, R2={longest_len:.0f}bp")
                result['I1'] = expected_i1
                result['R1'] = expected_r1
                result['R2'] = expected_r2
                result['read_lengths']['I1'] = shortest_len
                result['read_lengths']['R1'] = file_structures[expected_r1]['avg']
                result['read_lengths']['R2'] = longest_len
                result['validation_passed'] = True
                result['warnings'].append(f"3-file format: I1={shortest_len:.0f}bp, R1={result['read_lengths']['R1']:.0f}bp, R2={longest_len:.0f}bp")
            else:
                # Partial assignment: fill in missing slots with unassigned files
                if not result.get('I1') and expected_i1:
                    result['I1'] = expected_i1
                    result['read_lengths']['I1'] = shortest_len
                    logger.info(f"Assigned index file: {shortest_len:.0f}bp")
                
                if not result.get('R1') and expected_r1:
                    result['R1'] = expected_r1
                    result['read_lengths']['R1'] = file_structures[expected_r1]['avg']
                    logger.info(f"Assigned R1 file: {result['read_lengths']['R1']:.0f}bp")
                
                if not result.get('R2') and expected_r2:
                    result['R2'] = expected_r2
                    result['read_lengths']['R2'] = longest_len
                    logger.info(f"Assigned R2 file: {longest_len:.0f}bp")
                elif not result.get('R2') and unassigned:
                    # Last resort: assign any remaining unassigned file as R2
                    result['R2'] = unassigned[0]
                    result['read_lengths']['R2'] = file_structures[unassigned[0]]['avg']
                    logger.warning(f"Assigned remaining file as R2: {result['read_lengths']['R2']:.0f}bp")
    
    # Add I1 length if present
    if result['I1']:
        result['read_lengths']['I1'] = file_structures[result['I1']]['avg']
    
    return result


def generate_cellranger_name(sample_id: str, read_type: str, lane: int = 1) -> str:
    """
    Generate CellRanger-compatible filename.

    Format: {Sample}_S1_L{lane:03d}_{R1,R2,I1}_001.fastq.gz
    """
    return f"{sample_id}_S1_L{lane:03d}_{read_type}_001.fastq.gz"


def prepare_for_cellranger(fastq_paths: List[str], sample_id: str,
                           output_dir: str, copy_files: bool = True,
                           valid_r1_min: int = 24, valid_r1_max: int = 35,
                           auto_correct: bool = True, strict_10x: bool = False,
                           require_r2: bool = False,
                           lane: int = 1,
                           whitelist_dir: str = "",
                           rescue_min_match: float = 0.15,
                           rescue_sample_reads: int = 1000) -> Dict:
    """
    Prepare FASTQ files for CellRanger by renaming to standard format.

    Args:
        fastq_paths: List of input FASTQ file paths
        sample_id: Sample identifier to use in output names
        output_dir: Directory for renamed files
        copy_files: If True, copy files; if False, create symlinks
        valid_r1_min: Minimum valid R1 length for 10x (default: 24)
        valid_r1_max: Maximum valid R1 length for 10x (default: 35)
        auto_correct: Enable automatic R1/R2 swapping (default: True)
        strict_10x: Fail on non-10x data instead of warning (default: False)
        require_r2: Require an R2 read for Cell Ranger compatibility (default: False)
        lane: Lane number for output filenames (default: 1). Pass distinct lane
              numbers per SRR when grouping multiple SRRs under one SRX; Cell
              Ranger merges lanes natively when --sample matches.
        whitelist_dir: Directory with 10x barcode whitelist files. When non-empty,
            enables whitelist rescue — a positive barcode match overrides a negative
            length/entropy verdict (failure path only).
        rescue_min_match: Minimum whitelist match fraction to accept a rescue (default 0.15).
        rescue_sample_reads: Reads sampled per file for the match check (default 1000).

    Returns:
        Preparation report dictionary
    """
    report = {
        'sample_id': sample_id,
        'input_files': fastq_paths,
        'output_dir': output_dir,
        'success': False,
        'output_files': {},
        'classification': {},
        'validation': {
            'r1_length_bp': None,
            'r2_length_bp': None,
            'i1_length_bp': None,
            'is_10x_compatible': False,
            'swapped_r1_r2': False,
            'is_bulk_rnaseq': False,
            'validation_warnings': []
        },
        'errors': [],
        'warnings': []
    }
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Classify input files with validation
    classification = classify_fastq_files(fastq_paths, valid_r1_min, valid_r1_max, auto_correct)

    # Whitelist rescue: a positive 10x-barcode match overrides a negative
    # length/entropy verdict (ground truth beats the heuristic). Failure path only.
    if whitelist_dir and not classification.get('validation_passed', False):
        # Make the sibling module importable whether run as a script (bin/ is
        # sys.path[0]) or imported via importlib in tests (bin/ not on path).
        _here = os.path.dirname(os.path.abspath(__file__))
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import barcode_whitelist as _bw
        wls = _bw.load_whitelists(whitelist_dir)
        if wls:
            # Re-scan: classify_fastq_files scans internally but doesn't expose its
            # file_structures; the extra I/O is acceptable here (failure path only).
            structs = scan_all_read_structures(fastq_paths)
            resc = _bw.rescue_classification(
                fastq_paths, wls, min_match=rescue_min_match,
                n_reads=rescue_sample_reads,
                read_len_fn=lambda p: structs[p]['avg'])
            if resc:
                classification['R1'] = resc['R1']
                classification['R2'] = resc['R2']
                classification['I1'] = resc['I1']
                classification['validation_passed'] = True
                classification['is_bulk_rnaseq'] = False
                classification['barcode_generation'] = resc['barcode_generation']
                classification.setdefault('read_lengths', {})
                if resc['R1']: classification['read_lengths']['R1'] = structs[resc['R1']]['avg']
                if resc['R2']: classification['read_lengths']['R2'] = structs[resc['R2']]['avg']
                _scores = ", ".join(f"{k}={v}" for k, v in resc['match_scores'].items())
                classification['warnings'].append(
                    f"Whitelist rescue: {resc['barcode_generation']} barcode in "
                    f"{os.path.basename(resc['R1'])} (scores {_scores}); length/entropy "
                    f"verdict overridden by barcode ground truth")

    # Whitelist CONFIRMATION gate: the long-R1/entropy verdict is a heuristic — a
    # low-entropy window can be a genomic poly-A run rather than a real barcode, so
    # bulk can be falsely accepted as long-R1 10x. When the heuristic ACCEPTED a
    # sample via that path, require the chosen R1's first-16bp to actually match a
    # 10x barcode whitelist; otherwise overrule it as non-10x (loudly). Clean
    # short-barcode 10x (R1 length in range, no long_r1_10x flag) is exempt: its
    # length is direct evidence, and a whitelist veto there would risk a
    # chemistry-coverage false negative.
    if (whitelist_dir and classification.get('validation_passed', False)
            and classification.get('long_r1_10x', False)):
        _here = os.path.dirname(os.path.abspath(__file__))
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import barcode_whitelist as _bw
        wls = _bw.load_whitelists(whitelist_dir)
        r1_path = classification.get('R1')
        if wls and r1_path:
            best = max((_bw.match_fraction(r1_path, wl, rescue_sample_reads)
                        for wl in wls.values()), default=0.0)
            if best < rescue_min_match:
                classification['validation_passed'] = False
                classification['is_bulk_rnaseq'] = True
                classification['warnings'].append(
                    f"Whitelist confirmation FAILED: R1 {os.path.basename(r1_path)} "
                    f"first-16bp whitelist match {best:.3f} < {rescue_min_match} "
                    f"across {sorted(wls)} — entropy long-R1 verdict overruled as "
                    f"non-10x (likely bulk with a low-complexity window)")

    # Extract classification info (R1, R2, I1 paths only)
    report['classification'] = {
        k: v for k, v in classification.items() 
        if k in ['R1', 'R2', 'I1'] and v is not None
    }
    
    # Extract validation info
    report['validation']['is_10x_compatible'] = classification.get('validation_passed', False)
    report['validation']['swapped_r1_r2'] = classification.get('swapped_r1_r2', False)
    report['validation']['is_bulk_rnaseq'] = classification.get('is_bulk_rnaseq', False)
    report['validation']['validation_warnings'] = classification.get('warnings', [])
    
    # Add read lengths to validation
    read_lengths = classification.get('read_lengths', {})
    report['validation']['r1_length_bp'] = read_lengths.get('R1')
    report['validation']['r2_length_bp'] = read_lengths.get('R2')
    report['validation']['i1_length_bp'] = read_lengths.get('I1')
    
    # Add classification warnings to main warnings
    report['warnings'].extend(classification.get('warnings', []))
    
    # Validate we have at least R1
    if classification['R1'] is None:
        report['errors'].append("No R1 (Read 1) file identified")
        return report
    
    # Strict mode: reject any non-10x-compatible classification
    if strict_10x and not classification.get('validation_passed', False):
        error_msg = (
            "Sample is not 10x-compatible based on read structure "
            "(validation_passed=false)"
        )
        report['errors'].append(error_msg)
        return report

    # Check for bulk RNA-seq and fail if strict mode
    if classification.get('is_bulk_rnaseq', False):
        error_msg = "Sample is bulk RNA-seq, not 10x single-cell data"
        if strict_10x:
            report['errors'].append(error_msg)
            return report
        report['warnings'].append(f"{error_msg} - proceeding anyway")
    
    # Check for single-end warning / requirement
    if classification['R2'] is None:
        if require_r2:
            report['errors'].append(
                "R2 read is required for Cell Ranger but was not identified"
            )
            return report
        report['warnings'].append(
            "Single-end data detected. CellRanger may require paired-end data."
        )
    
    # Process each read type
    for read_type in ['R1', 'R2', 'I1']:
        source_path = classification.get(read_type)
        if source_path is None:
            continue

        # Generate new filename with lane number
        new_name = generate_cellranger_name(sample_id, read_type, lane=lane)
        dest_path = os.path.join(output_dir, new_name)

        # Cell Ranger reads .fastq.gz: a plain-text source is compressed into the destination
        compress_source = not source_path.endswith('.gz')
        if compress_source:
            report['warnings'].append(f"{read_type} file not gzipped, compressed into {new_name}")

        try:
            if compress_source:
                logger.info(f"Compressing {source_path} -> {dest_path}")
                if os.path.lexists(dest_path):
                    os.unlink(dest_path)
                with open(source_path, 'rb') as src_fh, gzip.open(dest_path, 'wb') as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh)
            elif copy_files:
                logger.info(f"Copying {source_path} -> {dest_path}")
                shutil.copy2(source_path, dest_path)
            else:
                logger.info(f"Creating symlink {dest_path} -> {source_path}")
                # Remove existing symlink if present
                if os.path.islink(dest_path):
                    os.unlink(dest_path)
                os.symlink(os.path.abspath(source_path), dest_path)
            
            report['output_files'][read_type] = {
                'source': source_path,
                'destination': dest_path,
                'size_bytes': os.path.getsize(source_path)
            }
            
        except Exception as e:
            report['errors'].append(f"Failed to process {read_type}: {str(e)}")
            return report
    
    report['success'] = True
    logger.info(f"Prepared {len(report['output_files'])} file(s) for CellRanger")
    
    return report


def prepare_batch(input_dir: str, output_base_dir: str, 
                  sample_mapping: Optional[Dict[str, str]] = None,
                  copy_files: bool = False) -> Dict:
    """
    Prepare multiple samples from a directory structure.
    
    Args:
        input_dir: Directory containing FASTQ files or subdirectories
        output_base_dir: Base directory for output
        sample_mapping: Optional dict mapping SRR IDs to sample names
        copy_files: Whether to copy (True) or symlink (False) files
        
    Returns:
        Batch processing report
    """
    batch_report = {
        'input_dir': input_dir,
        'output_dir': output_base_dir,
        'samples_processed': 0,
        'samples_failed': 0,
        'samples': {}
    }
    
    # Find all FASTQ files
    fastq_files = list(Path(input_dir).glob('*.fastq.gz')) + \
                  list(Path(input_dir).glob('*.fastq'))
    
    if not fastq_files:
        # Check for subdirectories
        for subdir in Path(input_dir).iterdir():
            if subdir.is_dir():
                sub_fastqs = list(subdir.glob('*.fastq.gz')) + \
                            list(subdir.glob('*.fastq'))
                if sub_fastqs:
                    sample_id = subdir.name
                    if sample_mapping and sample_id in sample_mapping:
                        sample_id = sample_mapping[sample_id]
                    
                    output_dir = os.path.join(output_base_dir, sample_id)
                    report = prepare_for_cellranger(
                        [str(f) for f in sub_fastqs],
                        sample_id,
                        output_dir,
                        copy_files
                    )
                    batch_report['samples'][sample_id] = report
                    
                    if report['success']:
                        batch_report['samples_processed'] += 1
                    else:
                        batch_report['samples_failed'] += 1
    else:
        # Group files by SRR ID prefix
        from collections import defaultdict
        groups = defaultdict(list)
        
        for fpath in fastq_files:
            # Extract SRR ID from filename like SRR12345_1.fastq.gz
            fname = fpath.stem
            if fname.endswith('.fastq'):
                fname = fname[:-6]
            
            # Find the base ID (before _1, _2, _3 suffix)
            parts = fname.rsplit('_', 1)
            if len(parts) == 2 and parts[1] in ['1', '2', '3']:
                base_id = parts[0]
            else:
                base_id = fname
            
            groups[base_id].append(str(fpath))
        
        for sample_id, files in groups.items():
            if sample_mapping and sample_id in sample_mapping:
                sample_id = sample_mapping[sample_id]
            
            output_dir = os.path.join(output_base_dir, sample_id)
            report = prepare_for_cellranger(
                files,
                sample_id,
                output_dir,
                copy_files
            )
            batch_report['samples'][sample_id] = report
            
            if report['success']:
                batch_report['samples_processed'] += 1
            else:
                batch_report['samples_failed'] += 1
    
    return batch_report


def main():
    parser = argparse.ArgumentParser(
        description="Prepare FASTQ files for CellRanger"
    )
    parser.add_argument(
        'fastq_files',
        nargs='+',
        help="FASTQ file(s) to prepare"
    )
    parser.add_argument(
        '--sample', '-s',
        required=True,
        help="Sample ID for output naming"
    )
    parser.add_argument(
        '--outdir', '-o',
        default='.',
        help="Output directory"
    )
    parser.add_argument(
        '--symlink',
        action='store_true',
        help="Create symlinks instead of copying files"
    )
    parser.add_argument(
        '--report', '-r',
        default='preparation_report.json',
        help="Path for JSON report output"
    )
    parser.add_argument(
        '--valid-r1-min',
        type=int,
        default=24,
        help="Minimum valid R1 length for 10x (default: 24)"
    )
    parser.add_argument(
        '--valid-r1-max',
        type=int,
        default=35,
        help="Maximum valid R1 length for 10x (default: 35)"
    )
    parser.add_argument(
        '--no-auto-correct',
        action='store_true',
        help="Disable automatic R1/R2 swapping"
    )
    parser.add_argument(
        '--strict-10x',
        action='store_true',
        help="Fail on non-10x data instead of warning"
    )
    parser.add_argument(
        '--require-r2',
        action='store_true',
        help="Fail if R2 is missing (recommended for Cell Ranger count)"
    )
    parser.add_argument('--barcode-whitelist-dir', default="",
        help="Dir with 10x barcode whitelists (737K-august-2016.txt, "
             "3M-february-2018_TRU.txt.gz, ...). Enables the whitelist rescue.")
    parser.add_argument('--rescue-min-match', type=float, default=0.15,
        help="Min first-16bp whitelist match fraction to rescue (default: 0.15)")
    parser.add_argument('--rescue-sample-reads', type=int, default=1000,
        help="Reads sampled per file for the whitelist match (default: 1000)")
    parser.add_argument(
        '--lane',
        type=int,
        default=1,
        help="Lane number for output filenames (default: 1). Use distinct values "
             "per SRR when multiple SRRs map to one SRX sample."
    )
    parser.add_argument(
        '--srr-list',
        default="",
        help="Comma-separated SRR IDs contributing to this sample (informational; "
             "written to the report for truth-check use)."
    )

    args = parser.parse_args()

    if args.barcode_whitelist_dir:
        _here = os.path.dirname(os.path.abspath(__file__))
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import barcode_whitelist as _bw
        try:
            _bw.require_whitelists(args.barcode_whitelist_dir)
        except _bw.WhitelistDirError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            sys.exit(_bw.EXIT_WHITELIST_MISSING)

    # Run preparation
    report = prepare_for_cellranger(
        fastq_paths=args.fastq_files,
        sample_id=args.sample,
        output_dir=args.outdir,
        copy_files=not args.symlink,
        valid_r1_min=args.valid_r1_min,
        valid_r1_max=args.valid_r1_max,
        auto_correct=not args.no_auto_correct,
        strict_10x=args.strict_10x,
        require_r2=args.require_r2,
        lane=args.lane,
        whitelist_dir=args.barcode_whitelist_dir,
        rescue_min_match=args.rescue_min_match,
        rescue_sample_reads=args.rescue_sample_reads,
    )
    if args.srr_list:
        report['srr_list'] = [s.strip() for s in args.srr_list.split(',') if s.strip()]
    
    # Write report
    report_path = os.path.join(args.outdir, args.report)
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"Report written to {report_path}")
    
    # Print summary
    print(f"\n{'='*50}")
    print(f"CellRanger Preparation Summary: {args.sample}")
    print(f"{'='*50}")
    print(f"Success: {report['success']}")
    print(f"Classification: {report['classification']}")
    
    # Print validation info
    val = report['validation']
    print(f"\nValidation:")
    print(f"  10x Compatible: {val['is_10x_compatible']}")
    if val['r1_length_bp']:
        print(f"  R1 Length: {val['r1_length_bp']:.1f} bp")
    if val['r2_length_bp']:
        print(f"  R2 Length: {val['r2_length_bp']:.1f} bp")
    if val['i1_length_bp']:
        print(f"  I1 Length: {val['i1_length_bp']:.1f} bp")
    if val['swapped_r1_r2']:
        print(f"  ⚠ R1/R2 were swapped for 10x compatibility")
    if val['is_bulk_rnaseq']:
        print(f"  ⚠ Sample appears to be bulk RNA-seq, not 10x")
    
    print(f"\nOutput files:")
    for read_type, info in report['output_files'].items():
        print(f"  {read_type}: {os.path.basename(info['destination'])}")
    
    if report['warnings']:
        print(f"\nWarnings:")
        for warn in report['warnings']:
            print(f"  • {warn}")
    
    if report['errors']:
        print(f"\nErrors:")
        for err in report['errors']:
            print(f"  • {err}")
    
    print(f"{'='*50}\n")
    
    # Exit with error if preparation failed
    if not report['success']:
        sys.exit(1)


if __name__ == "__main__":
    main()
