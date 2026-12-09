#!/usr/bin/env python3
"""
FASTQ Validation Module for the scforge-release upstream workflow

Validates FASTQ files for:
- Format integrity (4-line records)
- Read count consistency between paired files
- Gzip compression validity
- Read length distributions
"""

import gzip
import json
import argparse
import logging
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import Counter

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def is_gzipped(filepath: str) -> bool:
    """Check if file is gzip compressed."""
    with open(filepath, 'rb') as f:
        magic = f.read(2)
        return magic == b'\x1f\x8b'


def validate_gzip(filepath: str) -> Tuple[bool, str]:
    """Validate gzip file header (not full content for performance)."""
    if not is_gzipped(filepath):
        return True, "Not gzipped"
    
    try:
        # Just check we can open and read first few KB
        with gzip.open(filepath, 'rb') as f:
            f.read(65536)  # Read 64KB to validate header
        return True, ""
    except Exception as e:
        return False, f"Gzip validation failed: {str(e)}"


def count_reads(filepath: str) -> Tuple[int, Optional[str]]:
    """
    Count reads in FASTQ file.
    
    Returns:
        Tuple of (count, error_message)
    """
    opener = gzip.open if filepath.endswith('.gz') else open
    mode = 'rt' if filepath.endswith('.gz') else 'r'
    
    try:
        count = 0
        with opener(filepath, mode) as f:
            for line in f:
                count += 1
        
        if count % 4 != 0:
            return count // 4, f"Warning: Line count {count} not divisible by 4"
        return count // 4, None
    except Exception as e:
        return -1, str(e)


def validate_format(filepath: str, check_all: bool = False, 
                   sample_size: int = 10000) -> Dict:
    """
    Validate FASTQ format structure.
    
    Args:
        filepath: Path to FASTQ file
        check_all: If True, check entire file (slow for large files)
        sample_size: Number of records to sample if not checking all
        
    Returns:
        Validation result dict
    """
    opener = gzip.open if filepath.endswith('.gz') else open
    mode = 'rt' if filepath.endswith('.gz') else 'r'
    
    result = {
        'valid': True,
        'records_checked': 0,
        'errors': [],
        'read_lengths': Counter()
    }
    
    try:
        with opener(filepath, mode) as f:
            record_num = 0
            while True:
                if not check_all and record_num >= sample_size:
                    break
                    
                # Read 4 lines
                header = f.readline()
                if not header:
                    break
                    
                sequence = f.readline()
                plus = f.readline()
                quality = f.readline()
                
                record_num += 1
                
                # Validate header
                if not header.startswith('@'):
                    result['valid'] = False
                    result['errors'].append(
                        f"Record {record_num}: Header doesn't start with '@': {header[:50]}"
                    )
                    if len(result['errors']) >= 10:
                        break
                    continue
                
                # Validate plus line
                if not plus.startswith('+'):
                    result['valid'] = False
                    result['errors'].append(
                        f"Record {record_num}: Plus line doesn't start with '+'"
                    )
                    if len(result['errors']) >= 10:
                        break
                    continue
                
                # Validate sequence/quality length match
                seq_len = len(sequence.strip())
                qual_len = len(quality.strip())
                if seq_len != qual_len:
                    result['valid'] = False
                    result['errors'].append(
                        f"Record {record_num}: Length mismatch - seq={seq_len}, qual={qual_len}"
                    )
                    if len(result['errors']) >= 10:
                        break
                    continue
                
                # Track read length distribution
                result['read_lengths'][seq_len] += 1
            
            result['records_checked'] = record_num
            
    except Exception as e:
        result['valid'] = False
        result['errors'].append(f"File read error: {str(e)}")
    
    # Convert Counter to dict for JSON serialization
    result['read_lengths'] = dict(result['read_lengths'])
    
    return result


def _strip_mate_suffix(name: str) -> str:
    """``@id/1`` and ``@id/2`` -> ``@id`` (one trailing mate suffix, not a set of characters)."""
    return re.sub(r'/[12]$', '', name)


def validate_paired_reads(r1_path: str, r2_path: str) -> Dict:
    """
    Validate that paired-end files have matching read counts and headers.
    
    Args:
        r1_path: Path to R1 FASTQ
        r2_path: Path to R2 FASTQ
        
    Returns:
        Validation result dict
    """
    result = {
        'valid': True,
        'r1_count': 0,
        'r2_count': 0,
        'count_match': False,
        'header_sample_match': False,
        'errors': []
    }
    
    # Count reads in both files
    r1_count, r1_err = count_reads(r1_path)
    r2_count, r2_err = count_reads(r2_path)
    
    if r1_err and 'Warning' not in r1_err:
        result['errors'].append(f"R1 count error: {r1_err}")
        result['valid'] = False
    if r2_err and 'Warning' not in r2_err:
        result['errors'].append(f"R2 count error: {r2_err}")
        result['valid'] = False
        
    result['r1_count'] = r1_count
    result['r2_count'] = r2_count
    result['count_match'] = (r1_count == r2_count)
    
    if not result['count_match']:
        result['valid'] = False
        result['errors'].append(
            f"Read count mismatch: R1={r1_count:,}, R2={r2_count:,}"
        )
    
    # Sample check header correspondence (first 100 reads)
    try:
        opener1 = gzip.open if r1_path.endswith('.gz') else open
        opener2 = gzip.open if r2_path.endswith('.gz') else open
        mode = 'rt'
        
        with opener1(r1_path, mode) as f1, opener2(r2_path, mode) as f2:
            matches = 0
            compared = 0
            for _ in range(100):
                h1 = f1.readline()
                f1.readline()
                f1.readline()
                f1.readline()
                
                h2 = f2.readline()
                f2.readline()
                f2.readline()
                f2.readline()
                
                if not h1 or not h2:
                    break
                
                # Compare header base (before /1 or /2 suffix)
                h1_base = _strip_mate_suffix(h1.split()[0])
                h2_base = _strip_mate_suffix(h2.split()[0])
                
                compared += 1
                if h1_base == h2_base:
                    matches += 1
            
            result['header_sample_match'] = (compared == 0 or matches >= 0.9 * compared)  # 90% of the pairs examined (up to 100)
            if not result['header_sample_match']:
                result['valid'] = False
                result['errors'].append(
                    f"Header correspondence check: only {matches}/{compared} matched"
                )
                
    except Exception as e:
        result['errors'].append(f"Header check error: {str(e)}")
    
    return result


def validate_fastq_files(fastq_paths: List[str], sample_id: str = "sample", format_only: bool = False) -> Dict:
    """
    Main validation function for a set of FASTQ files.

    Args:
        fastq_paths: List of FASTQ file paths
        sample_id: Sample identifier for the report
        format_only: If True, skip paired-end check (use before R1/R2 assignment).

    Returns:
        Comprehensive validation report
    """
    report = {
        'sample_id': sample_id,
        'num_files': len(fastq_paths),
        'overall_valid': True,
        'files': {},
        'paired_validation': None,
        'errors': [],
        'warnings': []
    }
    
    # Categorize files
    r1_files = []
    r2_files = []
    index_files = []
    
    for fpath in fastq_paths:
        fname = os.path.basename(fpath)
        if '_R1_' in fname or '_1.fastq' in fname or fname.endswith('_1.fastq.gz'):
            r1_files.append(fpath)
        elif '_R2_' in fname or '_2.fastq' in fname or fname.endswith('_2.fastq.gz'):
            r2_files.append(fpath)
        elif '_I1_' in fname or '_I2_' in fname:
            index_files.append(fpath)
        else:
            # Try to determine by position
            r1_files.append(fpath)  # Default to R1 for unknown
    
    # Validate each file
    for fpath in fastq_paths:
        fname = os.path.basename(fpath)
        
        file_report = {
            'path': fpath,
            'exists': os.path.exists(fpath),
            'size_bytes': 0,
            'gzip_valid': None,
            'format_valid': None,
            'read_count': 0,
            'read_lengths': {}
        }
        
        if not file_report['exists']:
            report['errors'].append(f"File not found: {fpath}")
            report['overall_valid'] = False
            report['files'][fname] = file_report
            continue
        
        file_report['size_bytes'] = os.path.getsize(fpath)
        
        # Validate gzip
        if fpath.endswith('.gz'):
            gzip_valid, gzip_err = validate_gzip(fpath)
            file_report['gzip_valid'] = gzip_valid
            if not gzip_valid:
                report['errors'].append(f"{fname}: {gzip_err}")
                report['overall_valid'] = False
        
        # Validate format
        format_result = validate_format(fpath)
        file_report['format_valid'] = format_result['valid']
        file_report['read_lengths'] = format_result['read_lengths']
        
        if not format_result['valid']:
            report['errors'].extend(
                [f"{fname}: {err}" for err in format_result['errors']]
            )
            report['overall_valid'] = False
        
        # Count reads
        count, count_err = count_reads(fpath)
        file_report['read_count'] = count
        if count_err:
            if 'Warning' in count_err:
                report['warnings'].append(f"{fname}: {count_err}")
            else:
                report['errors'].append(f"{fname}: {count_err}")
                report['overall_valid'] = False
        
        report['files'][fname] = file_report
    
    # Validate paired-end correspondence (skip when format_only)
    if not format_only and len(r1_files) == 1 and len(r2_files) == 1:
        paired_result = validate_paired_reads(r1_files[0], r2_files[0])
        report['paired_validation'] = paired_result
        
        if not paired_result['valid']:
            report['errors'].extend(paired_result['errors'])
            report['overall_valid'] = False
    
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Validate FASTQ files for format and consistency"
    )
    parser.add_argument(
        'fastq_files',
        nargs='+',
        help="FASTQ file(s) to validate"
    )
    parser.add_argument(
        '--sample', '-s',
        default='sample',
        help="Sample identifier for the report"
    )
    parser.add_argument(
        '--output', '-o',
        default='validation_report.json',
        help="Output JSON report path"
    )
    parser.add_argument(
        '--format-only',
        action='store_true',
        help="Validate format only; skip paired-end correspondence (use before R1/R2 assignment)"
    )
    
    args = parser.parse_args()
    
    # Run validation
    logger.info(f"Validating {len(args.fastq_files)} file(s)...")
    report = validate_fastq_files(args.fastq_files, args.sample, format_only=args.format_only)
    
    # Write report
    with open(args.output, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"Report written to {args.output}")
    
    # Print summary
    print(f"\n{'='*50}")
    print(f"Validation Summary: {args.sample}")
    print(f"{'='*50}")
    print(f"Overall Valid: {report['overall_valid']}")
    print(f"Files Validated: {report['num_files']}")
    
    for fname, info in report['files'].items():
        status = "✓" if info.get('format_valid') else "✗"
        print(f"  {status} {fname}: {info.get('read_count', 0):,} reads")
    
    if report.get('paired_validation'):
        pv = report['paired_validation']
        match_status = "✓" if pv['count_match'] else "✗"
        print(f"\nPaired-end check: {match_status} R1={pv['r1_count']:,}, R2={pv['r2_count']:,}")
    
    if report['errors']:
        print(f"\nErrors ({len(report['errors'])}):")
        for err in report['errors'][:5]:
            print(f"  • {err}")
    
    if report['warnings']:
        print(f"\nWarnings ({len(report['warnings'])}):")
        for warn in report['warnings'][:5]:
            print(f"  • {warn}")
    
    print(f"{'='*50}\n")
    
    # Exit with error if validation failed
    if not report['overall_valid']:
        sys.exit(1)


if __name__ == "__main__":
    main()
