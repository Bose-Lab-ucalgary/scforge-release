#!/usr/bin/env python3
"""
SRA Extraction Module for the scforge-release upstream workflow

Extracts SRA files to FASTQ format using fasterq-dump with comprehensive
validation. Handles single-end, paired-end, and three-file (with index) outputs.

NOTE: Source SRA files are NEVER modified - read-only access only.
"""

import subprocess
import os
import sys
import json
import gzip
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_sra_id(sra_path: str) -> str:
    """Extract SRR ID from SRA file path."""
    return Path(sra_path).stem


def count_fastq_reads(fastq_path: str) -> int:
    """Count reads in a FASTQ file (gzipped or not)."""
    count = 0
    opener = gzip.open if fastq_path.endswith('.gz') else open
    mode = 'rt' if fastq_path.endswith('.gz') else 'r'
    try:
        with opener(fastq_path, mode) as f:
            for _ in f:
                count += 1
        return count // 4  # 4 lines per FASTQ record
    except Exception as e:
        logger.error(f"Error counting reads in {fastq_path}: {e}")
        return -1


def validate_fastq_format(fastq_path: str, sample_size: int = 1000) -> Tuple[bool, str]:
    """
    Validate FASTQ file format by checking structure of first N records.
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    opener = gzip.open if fastq_path.endswith('.gz') else open
    mode = 'rt' if fastq_path.endswith('.gz') else 'r'
    
    try:
        with opener(fastq_path, mode) as f:
            for i in range(sample_size):
                # Read 4 lines (one FASTQ record)
                header = f.readline()
                if not header:
                    break  # End of file
                sequence = f.readline()
                plus = f.readline()
                quality = f.readline()
                
                # Validate record structure
                if not header.startswith('@'):
                    return False, f"Record {i+1}: Header doesn't start with '@'"
                if not plus.startswith('+'):
                    return False, f"Record {i+1}: Plus line doesn't start with '+'"
                if len(sequence.strip()) != len(quality.strip()):
                    return False, f"Record {i+1}: Sequence and quality length mismatch"
                    
        return True, ""
    except Exception as e:
        return False, str(e)


def detect_read_configuration(output_files: List[str]) -> Dict:
    """
    Detect read configuration based on output files.
    
    Returns:
        Dict with 'type' (single, paired, three_file, four_file) and file assignments
    """
    num_files = len(output_files)
    
    if num_files == 1:
        return {
            'type': 'single',
            'R1': output_files[0],
            'R2': None,
            'I1': None,
            'warning': 'Single-end data may not be compatible with CellRanger'
        }
    elif num_files == 2:
        # Sort by suffix to ensure consistent assignment
        sorted_files = sorted(output_files)
        return {
            'type': 'paired',
            'R1': sorted_files[0],  # _1.fastq
            'R2': sorted_files[1],  # _2.fastq
            'I1': None
        }
    elif num_files == 3:
        # Three files: need to identify index by read length
        return detect_index_read(output_files)
    elif num_files == 4:
        # Two index reads (I1, I2) and the barcode and cDNA reads
        return detect_two_index_reads(output_files)
    else:
        return {
            'type': 'unknown',
            'error': f'Unexpected number of output files: {num_files}',
            'files': output_files
        }


def get_average_read_length(fastq_path: str, sample_size: int = 100) -> float:
    """Get average read length from first N reads."""
    opener = gzip.open if fastq_path.endswith('.gz') else open
    mode = 'rt' if fastq_path.endswith('.gz') else 'r'
    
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
                lengths.append(len(sequence))
        return sum(lengths) / len(lengths) if lengths else 0
    except Exception:
        return 0


def detect_index_read(output_files: List[str]) -> Dict:
    """
    Detect which file contains index reads based on read length.
    Index reads are typically 8-10bp for 10x Genomics.
    """
    file_lengths = []
    for f in output_files:
        avg_len = get_average_read_length(f)
        file_lengths.append((f, avg_len))
    
    # Sort by length
    file_lengths.sort(key=lambda x: x[1])
    
    # Shortest is likely index if < 20bp
    shortest = file_lengths[0]
    if shortest[1] < 20:
        # Index read identified
        remaining = [f for f, _ in file_lengths[1:]]
        remaining.sort()  # Sort remaining by name
        return {
            'type': 'three_file',
            'R1': remaining[0],
            'R2': remaining[1],
            'I1': shortest[0],
            'index_avg_length': shortest[1]
        }
    else:
        # No clear index read - treat as paired with extra file
        sorted_files = sorted(output_files)
        return {
            'type': 'three_file_no_index',
            'R1': sorted_files[0],
            'R2': sorted_files[1],
            'extra': sorted_files[2],
            'warning': 'Could not identify index read by length'
        }


def detect_two_index_reads(output_files: List[str]) -> Dict:
    """Four files: the two shortest (under 20 bp) are the index reads I1 and I2, the other two are R1 and R2."""
    by_length = sorted(((get_average_read_length(f), f) for f in output_files), key=lambda x: (x[0], x[1]))
    short, long_ = by_length[:2], by_length[2:]
    if short[1][0] >= 20:
        return {
            'type': 'unknown',
            'error': 'Four output files, but fewer than two index reads (under 20 bp) were found',
            'files': output_files,
        }
    r1, r2 = sorted(f for _, f in long_)
    i1, i2 = sorted(f for _, f in short)
    return {
        'type': 'four_file',
        'R1': r1,
        'R2': r2,
        'I1': i1,
        'I2': i2,
        'index_avg_length': short[1][0],
    }


def run_fasterq_dump(sra_path: str, output_dir: str, threads: int = 8) -> Tuple[bool, List[str]]:
    """
    Run fasterq-dump to extract SRA to FASTQ.
    
    Returns:
        Tuple of (success, list of output files)
    """
    sra_id = get_sra_id(sra_path)
    
    cmd = [
        'fasterq-dump',
        sra_path,
        '--outdir', output_dir,
        '--split-files',
        '--include-technical',
        '--threads', str(threads),
        '--progress'
    ]
    
    logger.info(f"Running: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True
        )
        logger.info(f"fasterq-dump completed successfully")
        
        # Find output files
        output_files = list(Path(output_dir).glob(f"{sra_id}*.fastq"))
        
        if not output_files:
            logger.error("No FASTQ files produced!")
            return False, []
            
        logger.info(f"Produced {len(output_files)} FASTQ file(s)")
        return True, [str(f) for f in output_files]
        
    except subprocess.CalledProcessError as e:
        logger.error(f"fasterq-dump failed: {e.stderr}")
        return False, []
    except FileNotFoundError:
        logger.error("fasterq-dump not found. Please ensure sra-tools is installed.")
        return False, []


def compress_fastq(fastq_path: str) -> str:
    """Compress FASTQ file with gzip."""
    output_path = f"{fastq_path}.gz"
    
    logger.info(f"Compressing {fastq_path}")
    try:
        subprocess.run(
            ['pigz', '-p', '4', fastq_path],
            check=True,
            capture_output=True
        )
        return output_path
    except FileNotFoundError:
        # Fall back to gzip if pigz not available
        subprocess.run(
            ['gzip', fastq_path],
            check=True,
            capture_output=True
        )
        return output_path


def extract_sra(sra_path: str, output_dir: str, threads: int = 8, 
                compress: bool = True) -> Dict:
    """
    Main extraction function with full validation.
    
    Args:
        sra_path: Path to source SRA file (read-only)
        output_dir: Directory for output FASTQ files
        threads: Number of threads for extraction
        compress: Whether to gzip output files
        
    Returns:
        Extraction report dictionary
    """
    sra_id = get_sra_id(sra_path)
    
    report = {
        'sra_id': sra_id,
        'sra_path': sra_path,
        'output_dir': output_dir,
        'success': False,
        'files': {},
        'read_configuration': None,
        'errors': [],
        'warnings': []
    }
    
    # Validate source file exists (read-only check)
    if not os.path.exists(sra_path):
        report['errors'].append(f"SRA file not found: {sra_path}")
        return report
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Run extraction
    success, output_files = run_fasterq_dump(sra_path, output_dir, threads)
    
    if not success:
        report['errors'].append("fasterq-dump extraction failed")
        return report
    
    # Compress files if requested
    if compress:
        compressed_files = []
        for f in output_files:
            compressed = compress_fastq(f)
            compressed_files.append(compressed)
        output_files = compressed_files
    
    # Detect read configuration
    config = detect_read_configuration(output_files)
    report['read_configuration'] = config
    
    if 'warning' in config:
        report['warnings'].append(config['warning'])
    if 'error' in config:
        report['errors'].append(config['error'])
        return report
    
    # Validate each output file
    for key in ['R1', 'R2', 'I1', 'I2']:
        fpath = config.get(key)
        if fpath and os.path.exists(fpath):
            # Validate format
            is_valid, error = validate_fastq_format(fpath)
            if not is_valid:
                report['errors'].append(f"{key} validation failed: {error}")
                return report
            
            # Count reads
            read_count = count_fastq_reads(fpath)
            if read_count < 0:
                report['errors'].append(f"Failed to count reads in {key}")
                return report
                
            report['files'][key] = {
                'path': fpath,
                'read_count': read_count,
                'size_bytes': os.path.getsize(fpath)
            }
    
    # Verify paired-end read counts match
    if config['type'] in ['paired', 'three_file', 'four_file']:
        r1_count = report['files'].get('R1', {}).get('read_count', 0)
        r2_count = report['files'].get('R2', {}).get('read_count', 0)
        if r1_count != r2_count:
            report['warnings'].append(
                f"Read count mismatch: R1={r1_count}, R2={r2_count}"
            )
    
    report['success'] = True
    logger.info(f"Extraction complete for {sra_id}: {config['type']} configuration")
    
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Extract SRA files to FASTQ with validation"
    )
    parser.add_argument(
        'sra_file',
        help="Path to SRA file (will not be modified)"
    )
    parser.add_argument(
        '--outdir', '-o',
        default='.',
        help="Output directory for FASTQ files"
    )
    parser.add_argument(
        '--threads', '-t',
        type=int,
        default=8,
        help="Number of threads for extraction"
    )
    parser.add_argument(
        '--no-compress',
        action='store_true',
        help="Skip gzip compression of output"
    )
    parser.add_argument(
        '--report', '-r',
        default='extraction_report.json',
        help="Path for JSON report output"
    )
    
    args = parser.parse_args()
    
    # Run extraction
    report = extract_sra(
        sra_path=args.sra_file,
        output_dir=args.outdir,
        threads=args.threads,
        compress=not args.no_compress
    )
    
    # Write report
    report_path = os.path.join(args.outdir, args.report)
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"Report written to {report_path}")
    
    # Exit with error if extraction failed
    if not report['success']:
        logger.error(f"Extraction failed: {report['errors']}")
        sys.exit(1)
    
    # Print summary
    print(f"\n{'='*50}")
    print(f"Extraction Summary: {report['sra_id']}")
    print(f"{'='*50}")
    print(f"Configuration: {report['read_configuration']['type']}")
    for key, info in report['files'].items():
        print(f"  {key}: {info['read_count']:,} reads")
    if report['warnings']:
        print(f"Warnings: {report['warnings']}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
