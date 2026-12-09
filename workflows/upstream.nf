/*
 * Upstream: reads -> Cell Ranger -> HPV counts.
 *
 * Takes the cohort of assets/samples.tsv from public reads (SRA, GSA-Human) to one Cell Ranger
 * output per sample against the hybrid GRCh38 + HPV reference of workflows/reference.nf, plus
 * per-gene HPV UMI counts per called cell.
 *
 * Usage:
 *   nextflow run workflows/upstream.nf \
 *       --samples assets/samples.tsv --start_step study \
 *       --transcriptome /path/to/reference_out/GRCh38_HPV \
 *       --cellranger_path /path/to/cellranger-9.0.1 \
 *       --outdir /path/to/upstream_out
 *
 * Entry points (--start_step):
 *   study       resolve + download the SRA studies of --samples, then everything below
 *   sra         <sra_input_dir>/*.sra  -> FASTQ -> validate -> prepare -> Cell Ranger
 *   fastq       <fastq_input_dir>/<sample>/*.fastq.gz -> validate -> prepare -> Cell Ranger
 *   prepare     <validated_input_dir>/<sample>/*.fastq.gz -> prepare -> Cell Ranger
 *   cellranger  <cellranger_input_dir>/<sample>/*.fastq.gz (Cell Ranger-ready) -> Cell Ranger
 *
 * Output: <outdir>/cellranger/<sample>/outs/, <outdir>/hpv_quantification/<sample>_hpv_quant.csv,
 * <outdir>/manifest.tsv, <outdir>/sample_status.tsv. See docs/upstream.md.
 *
 * Written in the strict Nextflow syntax: it runs under the default parser and under NXF_SYNTAX_PARSER=v2.
 */

// Default output directory (nextflow.config leaves `outdir` unset because the other workflows have their own).
params.outdir = "${params.results_dir}/upstream"

// Helper scripts live in <repo>/bin (this file is <repo>/workflows/upstream.nf).
def binDir() { return "${moduleDir}/../bin" }
def assetsDir() { return "${moduleDir}/../assets" }

def isSet(value) {
    if( value == null ) { return false }
    def s = value.toString().trim()
    return s && !s.startsWith('<')
}

def absPath(value) { return java.nio.file.Paths.get(value.toString()).toAbsolutePath().normalize().toString() }

// Directory that holds the `cellranger` executable, or '' to use the one on PATH.
def cellrangerDir() { return isSet(params.cellranger_path) ? params.cellranger_path.toString() : '' }

// A boolean parameter: true/false in a config file, but the string 'true'/'false' from the command line under the v2 parser.
def isTrue(value) { return value == true || value?.toString()?.trim()?.toLowerCase() == 'true' }

def cellrangerRequested() { return !isTrue(params.stop_before_cellranger) || params.start_step == 'cellranger' }

// ============================================================================
// COHORT TABLE AND CHEMISTRY OVERRIDES
// ============================================================================

def samplesSpec() {
    return (params.samples == null || params.samples.toString().trim() == '') ?
        "${moduleDir}/../assets/samples.tsv" : params.samples.toString().trim()
}

// A --samples value that looks like a file but is not one (a typo must not mean "no samples" or "all samples").
def samplesProblem() {
    def spec = samplesSpec()
    if( spec == 'all' ) { return null }
    def looksLikePath = spec.contains('/') || spec ==~ /(?i).*\.(tsv|csv|txt)$/
    if( looksLikePath && !file(spec).isFile() ) {
        return "--samples file not found: ${spec} (use a cohort table, 'all' for no filter, or a comma-separated list of sample ids)"
    }
    return null
}

// Rows of --samples: the cohort table, 'all' (null: no filter) or a comma-separated list of sample ids.
def loadCohort() {
    def spec = samplesSpec()
    if( spec == 'all' || samplesProblem() ) { return null }
    def f = file(spec)
    if( f.isFile() ) {
        return f.splitCsv(header: true, sep: '\t')
    }
    return spec.split(',').collect { v -> v.trim() }.findAll { v -> v }.collect { v -> [sample_id: v] }
}

// sample_id -> chemistry. Rows of the overrides file (`#` lines ignored, `skip` removes a sample from
// Cell Ranger); a non-empty `chemistry_override` in the cohort table wins over the file.
def loadChemistryOverrides(cohort) {
    def overrides = [:]
    def spec = isSet(params.sample_chemistry_overrides_file) ?
        params.sample_chemistry_overrides_file.toString() : "${moduleDir}/../assets/sample_chemistry_overrides.tsv"
    def f = file(spec)
    if( f.exists() ) {
        f.readLines()
            .collect { l -> l.trim() }
            .findAll { l -> l && !l.startsWith('#') }
            .collect { l -> l.split('\t', -1) }
            .findAll { parts -> parts.size() >= 2 && parts[0] && parts[1] && parts[0] != 'sample_id' }
            .each { parts -> overrides[parts[0]] = parts[1] }
    }
    else {
        log.info "Chemistry overrides file not found (${f}); --chemistry=auto for every sample"
    }
    (cohort ?: []).each { row ->
        def v = (row.chemistry_override ?: '').toString().trim()
        if( v ) { overrides[row.sample_id.toString()] = v }
    }
    return overrides
}

def parseStudyIds(cohort) {
    def raw = (params.study_ids ?: '').toString().trim()
    def ids
    if( raw ) {
        def f = file(raw)
        ids = (f.exists() && f.isFile()) ?
            f.readLines().collect { l -> l.trim() }.findAll { l -> l && !l.startsWith('#') } :
            raw.split(',').collect { v -> v.trim() }.findAll { v -> v }
    }
    else {
        ids = (cohort ?: []).findAll { r -> r.source == 'SRA' && r.study }.collect { r -> r.study.toString() }
    }
    return ids.unique()
}

// ============================================================================
// INPUT CHECKS (run lazily, after the Cell Ranger check has passed)
// ============================================================================
def inputProblem(String step, cohort) {
    def valid = ['study', 'sra', 'fastq', 'prepare', 'cellranger']
    if( !valid.contains(step) ) {
        return "Invalid --start_step '${step}'. Must be one of: ${valid.join(', ')}"
    }
    if( samplesProblem() ) {
        return samplesProblem()
    }
    if( !isSet(params.transcriptome) ) {
        return "Missing required parameter --transcriptome (the GRCh38_HPV reference built by workflows/reference.nf; see docs/upstream.md)"
    }
    if( !file(params.transcriptome).isDirectory() ) {
        return "--transcriptome is not a directory: ${params.transcriptome}"
    }
    if( step == 'study' ) {
        if( parseStudyIds(cohort).isEmpty() ) {
            return "--start_step study needs SRA studies: put them in --samples (source SRA, column study) or pass --study_ids"
        }
        return null
    }
    def key = [sra: 'sra_input_dir', fastq: 'fastq_input_dir', prepare: 'validated_input_dir', cellranger: 'cellranger_input_dir'][step]
    def dir = params[key]
    if( !isSet(dir) ) {
        return "--start_step ${step} requires --${key}"
    }
    if( !file(dir).isDirectory() ) {
        return "--${key} is not a directory: ${dir}"
    }
    return null
}

// ============================================================================
// PROCESSES
// ============================================================================

// Pre-flight: the first process. A missing Cell Ranger stops the run before any sample is touched.
def cellrangerCheck(boolean stub) {
    def crDir = cellrangerDir()
    return """
    set -euo pipefail
    cr_dir='${crDir}'
    if [ -n "\$cr_dir" ]; then cr_bin="\$cr_dir/cellranger"; else cr_bin="\$(command -v cellranger || true)"; fi
    if [ -z "\$cr_bin" ] || [ ! -x "\$cr_bin" ]; then
        echo "ERROR: Cell Ranger not found or not executable (--cellranger_path='${crDir}')." >&2
        echo "Set --cellranger_path to the directory that contains the 'cellranger' executable, or put cellranger on PATH. Install steps: README#install" >&2
        exit 1
    fi
    ${stub ? 'echo "cellranger found: \$cr_bin (version check skipped in -stub mode)"' : '"\$cr_bin" --version'}
    ${pythonCheck()}
    """
}

// Pre-flight: --python_bin runs every helper script (and the status writer of nextflow.config). On many cluster nodes the
// `python3` of PATH is the system Python 3.6, which cannot run them, so say so before any job starts. Checked on the node
// that runs the first process, where the interpreter will be used.
def pythonCheck() {
    def mods = []
    if( isTrue(params.run_hpv_quantification) ) { mods << 'pysam' }
    if( params.start_step.toString() == 'study' ) { mods << 'pysradb' << 'openpyxl' }
    return """
    py='${params.python_bin}'
    hint="Set --python_bin to the project interpreter (docs/upstream.md)."
    if ! pyver="\$("\$py" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null)" || [ -z "\$pyver" ]; then
        echo "ERROR: --python_bin='\$py' cannot be run as a Python interpreter. \$hint" >&2
        exit 1
    fi
    if ! "\$py" -c 'import sys; sys.exit(0 if sys.version_info[:2] >= (3, 12) else 1)'; then
        echo "ERROR: --python_bin='\$py' is Python \$pyver; the helper scripts need Python 3.12 or newer. \$hint" >&2
        exit 1
    fi
    missing=""
    for mod in ${mods.join(' ')}; do
        "\$py" -c "import \$mod" 2>/dev/null || missing="\$missing \$mod"
    done
    if [ -n "\$missing" ]; then
        echo "ERROR: --python_bin='\$py' (Python \$pyver) cannot import:\$missing. \$hint" >&2
        exit 1
    fi
    echo "python: \$py (\$pyver)"
    """
}

process CHECK_CELLRANGER {
    label 'low_memory'

    output:
    val('ok'), emit: ok

    script:
    cellrangerCheck(false)

    stub:
    cellrangerCheck(true)
}

process SRA_EXTRACT {
    tag "${sra_id}"
    label 'high_memory'

    publishDir "${params.fastq_raw_dir}", mode: 'symlink', pattern: "*.fastq.gz", enabled: params.fastq_raw_dir != null

    input:
    tuple val(sra_id), path(sra_file)

    output:
    tuple val(sra_id), path("*.fastq.gz"), emit: fastqs
    path("extraction_report.json"), emit: report

    script:
    """
    ${params.python_bin} ${binDir()}/sra_extract.py \\
        ${sra_file} \\
        --outdir . \\
        --threads ${task.cpus} \\
        --report extraction_report.json
    """

    stub:
    """
    touch ${sra_id}_1.fastq.gz ${sra_id}_2.fastq.gz
    echo '{}' > extraction_report.json
    """
}

process VALIDATE_FASTQS {
    tag "${sample_id}"
    label 'low_memory'
    errorStrategy 'ignore'  // a sample with corrupt or malformed FASTQs is skipped, not fatal

    input:
    tuple val(sample_id), path(fastqs)

    output:
    tuple val(sample_id), path(fastqs), emit: validated
    path("validation_report.json"), emit: report

    script:
    """
    ${params.python_bin} ${binDir()}/validate_fastq.py \\
        ${fastqs} \\
        --sample ${sample_id} \\
        --output validation_report.json \\
        --format-only
    """

    stub:
    """
    echo '{"sample":"${sample_id}","stub":true}' > validation_report.json
    """
}

process VALIDATE_PREPARED_FASTQS {
    tag "${sample_id}"
    label 'low_memory'
    errorStrategy 'ignore'  // a sample whose prepared FASTQs fail validation is skipped, not fatal

    input:
    tuple val(sample_id), path(fastq_dir)

    output:
    tuple val(sample_id), path(fastq_dir), emit: validated_prepared
    path("prepared_validation_report.json"), emit: report

    script:
    """
    fastqs=\$(find -L "${fastq_dir}" -maxdepth 1 -name "*.fastq.gz" | sort | tr '\\n' ' ')
    ${params.python_bin} ${binDir()}/validate_fastq.py \$fastqs \\
        --sample ${sample_id} \\
        --output prepared_validation_report.json
    """

    stub:
    """
    echo '{"sample":"${sample_id}","stub":true}' > prepared_validation_report.json
    """
}

// Shell lines that name the barcode whitelist directory of the Cell Ranger that will be used:
// --barcode_whitelist_dir, else the installation of `<--cellranger_path>/cellranger` or of the `cellranger` on
// PATH, resolved inside the task on the node that runs it. A Cell Ranger 9 installation is
// `<CR>/cellranger -> bin/cellranger` with the whitelists in `<CR>/lib/python/cellranger/barcodes`, and either
// `<CR>` or `<CR>/bin` may be given, so the candidates next to the command, next to its real file and one level
// above that real file are tried in turn.
def whitelistShell() {
    if( isSet(params.barcode_whitelist_dir) ) {
        return ['', "--barcode-whitelist-dir '${params.barcode_whitelist_dir}'"]
    }
    def crDir = cellrangerDir()
    def find = crDir ? "cr_bin='${crDir}/cellranger'" : 'cr_bin="$(command -v cellranger || true)"'
    def setup = find + '''
    if [ -z "$cr_bin" ] || [ ! -x "$cr_bin" ]; then echo "ERROR: whitelist rescue needs a cellranger executable (--cellranger_path, cellranger on PATH) or --barcode_whitelist_dir" >&2; exit 78; fi
    real_dir="$(dirname "$(readlink -f "$cr_bin")")"
    wl_dir=""
    for cand in "$(dirname "$cr_bin")/lib/python/cellranger/barcodes" "$real_dir/../lib/python/cellranger/barcodes" "$real_dir/lib/python/cellranger/barcodes"; do
        if [ -d "$cand" ]; then wl_dir="$cand"; break; fi
    done
    if [ -z "$wl_dir" ]; then wl_dir="$(dirname "$cr_bin")/lib/python/cellranger/barcodes"; fi   # the prepare step names it in its error
    '''
    return [setup, '--barcode-whitelist-dir "$wl_dir"']
}

process PREPARE_CELLRANGER {
    tag "${sample_id}"
    label 'low_memory'
    // A sample that cannot be prepared (e.g. bulk RNA-seq) is skipped, not fatal. Exit 78 (rescue requested
    // but no barcode whitelist available) is a configuration error and stops the run.
    errorStrategy { task.exitStatus == 78 ? 'terminate' : 'ignore' }

    input:
    tuple val(sample_id), path(fastqs), val(assume_10x), val(rescue)

    output:
    tuple val(sample_id), path("${sample_id}"), emit: prepared_fastqs
    path("${sample_id}/preparation_report.json"), emit: report

    script:
    def strict_flag = isTrue(params.strict_10x_validation) ? "--strict-10x" : ""
    def require_r2_flag = isTrue(params.cellranger_require_r2) ? "--require-r2" : ""
    // A chemistry override confirms the sample as 10x single-cell. The confirmation lifts the entropy bulk-veto of the
    // pass-through inputs, the ones that are already Cell Ranger-named (GSA-Human); reads that come from SRA runs reach
    // Cell Ranger through the length and entropy checks and the barcode-whitelist rescue (`whitelist_rescue` of samples.tsv).
    def assume_10x_flag = assume_10x ? "--assume-10x" : ""
    def wl = (isTrue(params.barcode_whitelist_rescue) || rescue) ? whitelistShell() : ['', '']
    def extra = [strict_flag, require_r2_flag, assume_10x_flag, wl[1]].findAll { f -> f }.join(' ')
    """
    ${wl[0]}
    ${params.python_bin} ${binDir()}/prepare_cellranger_dispatch.py ${fastqs} \\
        --sample ${sample_id} \\
        --outdir ${sample_id} \\
        --report preparation_report.json \\
        --valid-r1-min ${params.valid_r1_min} \\
        --valid-r1-max ${params.valid_r1_max} \\
        ${extra}
    """

    stub:
    """
    mkdir -p ${sample_id}
    for f in ${fastqs}; do ln -s "\$(readlink -f "\$f")" "${sample_id}/\$(basename "\$f")"; done
    echo '{"sample":"${sample_id}","stub":true}' > ${sample_id}/preparation_report.json
    """
}

process SCREEN_CELLRANGER_INPUT {
    tag "${sample_id}"
    label 'low_memory'

    publishDir "${params.outdir}/screening", mode: 'copy', pattern: "*.json"

    input:
    tuple val(sample_id), path(fastq_dir)

    output:
    tuple val(sample_id), path("${sample_id}_screen_report.json"), emit: report

    script:
    def require_r2_flag = isTrue(params.cellranger_require_r2) ? "--require-r2" : ""
    """
    ${params.python_bin} ${binDir()}/screen_cellranger_ready.py \\
        --sample-id "${sample_id}" \\
        --fastq-dir "${fastq_dir}" \\
        --report "${sample_id}_screen_report.json" \\
        --valid-r1-min ${params.valid_r1_min} \\
        --valid-r1-max ${params.valid_r1_max} \\
        ${require_r2_flag}
    """

    stub:
    """
    echo '{"sample_id":"${sample_id}","pass":true,"reason":"stub"}' > ${sample_id}_screen_report.json
    """
}

// SRR -> SRX/GSM/GSE via NCBI; one run per pipeline invocation.
process FETCH_SRR_METADATA {
    label 'low_memory'
    errorStrategy 'ignore'  // non-fatal: the workflow falls back to the ids it already has

    publishDir "${params.outdir}/metadata", mode: 'copy', pattern: "*.{csv,json}"

    input:
    path(ids_file)

    output:
    path("run_metadata.csv"),  emit: metadata_csv,  optional: true
    path("srx_groups.json"),   emit: groups_json,   optional: true

    script:
    // The NCBI cache steers the metadata, so it is private: a directory in the task, or --ncbi_cache_dir.
    def cache_dir = isSet(params.ncbi_cache_dir) ? params.ncbi_cache_dir : 'ncbi_cache'
    """
    ${params.python_bin} ${binDir()}/build_srr_metadata.py \\
        --srr-ids-file "${ids_file}" \\
        --out-csv run_metadata.csv \\
        --out-groups-json srx_groups.json \\
        --cache-dir '${cache_dir}'
    """

    stub:
    """
    echo '[]' > srx_groups.json
    touch run_metadata.csv
    """
}

// Study mode: study accession -> run list, filtered for single-cell data.
process RESOLVE_STUDY {
    tag "${study_id}"
    label 'low_memory'
    errorStrategy { task.attempt < 3 ? 'retry' : 'finish' }
    maxRetries 3

    publishDir "${params.outdir}/study_resolution/per_study", mode: 'copy'

    input:
    val(study_id)

    output:
    tuple val(study_id), path("${study_id}_runs.tsv"), path("${study_id}_report.json"), emit: study

    script:
    """
    # CA bundle for HTTPS calls into ENA/NCBI from compute nodes (RHEL path, then Debian path).
    if [ -z "\${SSL_CERT_FILE:-}" ]; then
        if [ -f /etc/pki/tls/certs/ca-bundle.crt ]; then
            export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
            export REQUESTS_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt
        elif [ -f /etc/ssl/certs/ca-certificates.crt ]; then
            export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
            export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
        fi
    fi

    ${params.python_bin} ${binDir()}/resolve_study.py \\
        --study-id "${study_id}" \\
        --out-tsv "${study_id}_runs.tsv" \\
        --out-report "${study_id}_report.json" \\
        --include-strategies "${params.study_include_strategies}" \\
        --exclude-strategies "${params.study_exclude_strategies}" \\
        --sc-keywords "${params.study_sc_keywords}"
    """

    stub:
    """
    echo -e "requested_study_id\\trun_accession\\texperiment_accession\\tfilter_decision\\tfilter_reason\\tfastq_ftp" > ${study_id}_runs.tsv
    echo '{"study_id":"${study_id}","total_runs":0,"included_count":0,"excluded_count":0,"included_srx_count":0,"ena_fastq_available_count":0,"sra_fallback_required_count":0,"filter_reason_counts":{},"excluded_runs":[]}' > ${study_id}_report.json
    """
}

process AGGREGATE_STUDY_MANIFEST {
    label 'low_memory'
    errorStrategy 'finish'

    publishDir "${params.outdir}/study_resolution", mode: 'copy'

    input:
    path(tsvs)
    path(reports)

    output:
    path("study_srr_manifest.tsv"),       emit: srr_manifest
    path("study_srx_manifest.tsv"),       emit: srx_manifest
    path("study_srx_records.json"),       emit: records_json
    path("study_resolution_report.json"), emit: report

    script:
    def fail_flag = isTrue(params.study_fail_on_empty) ? "--fail-on-empty" : ""
    """
    ${params.python_bin} ${binDir()}/aggregate_study_manifest.py \\
        --in-tsvs ${tsvs} \\
        --in-reports ${reports} \\
        --out-srr-manifest study_srr_manifest.tsv \\
        --out-srx-manifest study_srx_manifest.tsv \\
        --out-records-json study_srx_records.json \\
        --out-report study_resolution_report.json \\
        ${fail_flag}
    """

    stub:
    """
    echo -e "requested_study_id\\trun_accession\\tfilter_decision" > study_srr_manifest.tsv
    echo -e "experiment_accession\\tn_runs" > study_srx_manifest.tsv
    echo '[]' > study_srx_records.json
    echo '{"study_count":0,"studies":[],"included_run_count":0,"included_srx_count":0}' > study_resolution_report.json
    """
}

process DOWNLOAD_FASTQ {
    tag "${srx}"
    label 'high_memory'
    errorStrategy { task.exitStatus in [143, 137, 104, 134, 139, 140] ? 'retry' : 'ignore' }
    maxRetries 3

    publishDir "${params.fastq_raw_dir}", mode: params.publish_mode, pattern: "*/**", enabled: params.fastq_raw_dir != null
    publishDir "${params.outdir}/study_resolution/download_reports", mode: 'copy', pattern: "*_download_report.json"

    input:
    tuple val(srx), path(records_json)

    output:
    tuple val(srx), path("${srx}/*.fastq.gz"), emit: fastqs, optional: true
    path("${srx}_download_report.json"),       emit: report,  optional: true

    script:
    def sra_cache_flag = isSet(params.study_sra_cache_dir) ? "--sra-cache-dir ${params.study_sra_cache_dir}" : ""
    def temp_flag = task.workDir ? "--temp-dir ${task.workDir}" : ""
    """
    ${params.python_bin} ${binDir()}/download_fastq_srx.py \\
        --srx "${srx}" \\
        --records-json "${records_json}" \\
        --outdir . \\
        --threads ${task.cpus} \\
        --mode ${params.study_download_mode} \\
        --report ${srx}_download_report.json \\
        ${sra_cache_flag} \\
        ${temp_flag}
    """

    stub:
    """
    mkdir -p ${srx}
    touch ${srx}/${srx}_S1_L001_R1_001.fastq.gz
    touch ${srx}/${srx}_S1_L001_R2_001.fastq.gz
    echo '{"experiment_accession":"${srx}","n_runs":0,"n_ok":0,"n_failed":0}' > ${srx}_download_report.json
    """
}

// Checks the prepared FASTQ directory against the SRRs expected from srx_groups.json.
process VERIFY_SRR_COMPLETENESS {
    tag "${sample_id}"
    label 'low_memory'
    errorStrategy 'ignore'

    publishDir "${params.outdir}/verification", mode: 'copy', pattern: "*.json"

    input:
    tuple val(sample_id), path(fastq_dir), path(groups_json)

    output:
    tuple val(sample_id), path(fastq_dir), path("${sample_id}_verify_report.json"), emit: verified

    script:
    """
    ${params.python_bin} ${binDir()}/verify_srr_completeness.py \\
        --sample-id "${sample_id}" \\
        --fastq-dir "${fastq_dir}" \\
        --groups-json "${groups_json}" \\
        --report "${sample_id}_verify_report.json" || true
    """

    stub:
    """
    echo '{"sample_id":"${sample_id}","verify_pass":null,"verify_type":"no_metadata","missing_srrs":[],"extra_srrs":[],"notes":"stub"}' > ${sample_id}_verify_report.json
    """
}

process CELLRANGER_COUNT {
    tag "${sample_id}"
    label 'cellranger'

    publishDir "${params.outdir}/cellranger", mode: params.publish_mode, pattern: "*/outs/**"

    input:
    tuple val(sample_id), path(fastq_dir), val(chemistry)

    output:
    tuple val(sample_id), path("${sample_id}/outs/filtered_feature_bc_matrix"), emit: filtered_matrix, optional: true
    tuple val(sample_id), path("${sample_id}/outs/web_summary.html"), emit: web_summary, optional: true
    tuple val(sample_id), path("${sample_id}/outs/possorted_genome_bam.bam"), emit: bam, optional: true
    tuple val(sample_id), path("${sample_id}/outs/possorted_genome_bam.bam.bai"), emit: bam_index, optional: true
    path("${sample_id}/outs/**"), emit: all_outputs, optional: true

    when:
    !isTrue(params.stop_before_cellranger)

    script:
    def mem_gb = task.memory.toGiga()
    def create_bam_flag = isTrue(params.create_bam) ? "--create-bam=true" : "--create-bam=false"
    def crDir = cellrangerDir()
    def transcriptome = absPath(params.transcriptome)
    def run_dir = isSet(params.scratch_dir) ? "${params.scratch_dir}/${sample_id}_cellranger_attempt${task.attempt}" : ""
    """
    set -euo pipefail
    task_dir="\$PWD"
    run_dir="${run_dir}"
    keep_on_failure="${params.keep_scratch_on_failure}"

    cleanup_scratch() {
        exit_code=\$?
        if [ -n "\$run_dir" ] && [ -d "\$run_dir" ]; then
            if [ \$exit_code -eq 0 ] || [ "\$keep_on_failure" != "true" ]; then rm -rf "\$run_dir"; else echo "Keeping scratch directory after failure: \$run_dir"; fi
        fi
    }
    trap cleanup_scratch EXIT

    if [ -n '${crDir}' ]; then export PATH="${crDir}:\$PATH"; fi
    command -v cellranger >/dev/null 2>&1 || { echo "ERROR: cellranger not found (--cellranger_path)" >&2; exit 1; }
    cellranger --version
    echo "Sample: ${sample_id}  chemistry: ${chemistry}  transcriptome: ${transcriptome}  cpus: ${task.cpus}  mem: ${mem_gb} GB"

    FASTQ_ABS_PATH=\$(readlink -f "${fastq_dir}")
    if [ -n "\$run_dir" ]; then mkdir -p "\$run_dir"; cd "\$run_dir"; fi

    cellranger count \\
        --id="run_${sample_id}" \\
        --transcriptome="${transcriptome}" \\
        --fastqs="\$FASTQ_ABS_PATH" \\
        --sample="${sample_id}" \\
        --chemistry=${chemistry} \\
        ${create_bam_flag} \\
        --localcores=${task.cpus} \\
        --localmem=${mem_gb}

    # Bring the run directory back next to the task, named after the sample.
    rm -rf "\$task_dir/${sample_id}"
    if [ -n "\$run_dir" ]; then
        mkdir -p "\$task_dir/${sample_id}"
        if command -v rsync >/dev/null 2>&1; then rsync -a "run_${sample_id}/" "\$task_dir/${sample_id}/"; else cp -a "run_${sample_id}/." "\$task_dir/${sample_id}/"; fi
    else
        mv "run_${sample_id}" "${sample_id}"
    fi
    echo "Cell Ranger count completed for ${sample_id}"
    """

    stub:
    """
    mkdir -p ${sample_id}/outs/filtered_feature_bc_matrix ${sample_id}/outs/raw_feature_bc_matrix
    for d in filtered_feature_bc_matrix raw_feature_bc_matrix; do
        : > ${sample_id}/outs/\$d/barcodes.tsv.gz
        : > ${sample_id}/outs/\$d/features.tsv.gz
        : > ${sample_id}/outs/\$d/matrix.mtx.gz
    done
    : > ${sample_id}/outs/raw_feature_bc_matrix.h5
    : > ${sample_id}/outs/possorted_genome_bam.bam
    : > ${sample_id}/outs/possorted_genome_bam.bam.bai
    : > ${sample_id}/outs/web_summary.html
    printf 'Estimated Number of Cells\\n0\\n' > ${sample_id}/outs/metrics_summary.csv
    """
}

// chrHPV annotation of the reference that Cell Ranger counted against, so the gene intervals always
// match the contigs of that reference.
process EXTRACT_HPV_GTF {
    label 'low_memory'

    input:
    val(transcriptome)

    output:
    path("hpv_genes.gtf")

    script:
    """
    set -euo pipefail
    if [ -s "${transcriptome}/genes/genes.gtf" ]; then reader="cat"; src="${transcriptome}/genes/genes.gtf"
    elif [ -s "${transcriptome}/genes/genes.gtf.gz" ]; then reader="gzip -dc"; src="${transcriptome}/genes/genes.gtf.gz"
    else echo "ERROR: no genes/genes.gtf[.gz] in ${transcriptome}" >&2; exit 1; fi
    \$reader "\$src" | awk -F'\\t' '\$1 ~ /^chrHPV/' > hpv_genes.gtf
    if [ ! -s hpv_genes.gtf ]; then echo "ERROR: no chrHPV records in \$src; is --transcriptome the hybrid GRCh38_HPV reference?" >&2; exit 1; fi
    """

    stub:
    """
    printf 'chrHPV16\\tPaVE\\texon\\t1\\t99\\t.\\t+\\t.\\tgene_id "HPV16_E6"; transcript_id "HPV16_E6-1"; gene_name "E6";\\n' > hpv_genes.gtf
    """
}

// Per-gene HPV UMIs per called cell (overlap-aware).
process QUANTIFY_HPV_GENES {
    tag "${sample_id}"
    label 'low_memory'

    publishDir "${params.outdir}/hpv_quantification", mode: 'copy', pattern: "*_hpv_quant.csv"

    input:
    tuple val(sample_id), path(bam), path(bam_index), path(hpv_gtf), path(filtered_matrix, stageAs: 'filtered_feature_bc_matrix')

    output:
    tuple val(sample_id), path("${sample_id}_hpv_quant.csv"), emit: matrix
    path("${sample_id}_hpv_quant.log"), emit: log, optional: true

    when:
    isTrue(params.run_hpv_quantification)

    script:
    // Only called cells are counted: the filtered matrix of the sample must be present (a Cell Ranger success writes it).
    def min_mapq = params.hpv_min_mapq != null ? params.hpv_min_mapq : 10
    """
    BARCODES_FILE="filtered_feature_bc_matrix/barcodes.tsv.gz"
    if [[ ! -s "\${BARCODES_FILE}" ]]; then
        echo "ERROR: filtered_feature_bc_matrix/barcodes.tsv.gz is absent for ${sample_id}: the viral UMIs are counted in called cells only." 1>&2
        exit 1
    fi

    ${params.python_bin} ${binDir()}/quantify_hpv_genes.py \\
        --bam ${bam} \\
        --gtf ${hpv_gtf} \\
        --sample-id ${sample_id} \\
        --out ${sample_id}_hpv_quant.csv \\
        --min-mapq ${min_mapq} \\
        --barcodes \${BARCODES_FILE} \\
        2> ${sample_id}_hpv_quant.log
    """

    stub:
    """
    printf 'sample_id,cell_barcode,gene_id,gene_name,hpv_type,umi_count\\n' > ${sample_id}_hpv_quant.csv
    """
}

// manifest.tsv: sample_id, origin, path (relative to <outdir>) of every sample with a Cell Ranger output.
process WRITE_MANIFEST {
    label 'low_memory'

    publishDir "${params.outdir}", mode: 'copy'

    input:
    path(ids_file)

    output:
    path("manifest.tsv")

    script:
    """
    ${params.python_bin} ${binDir()}/merge_cohorts.py manifest \\
        --ids-file "${ids_file}" --origin "${params.origin_label}" --out manifest.tsv
    """

    stub:
    """
    ${params.python_bin} ${binDir()}/merge_cohorts.py manifest \\
        --ids-file "${ids_file}" --origin "${params.origin_label}" --out manifest.tsv
    """
}

// ============================================================================
// CHANNEL BUILDERS
// ============================================================================
def buildSRAChannel() {
    return channel
        .fromPath("${params.sra_input_dir}/*.sra")
        .map { f -> [f.baseName, f] }
}

// Nested layouts (<sample>/*.fastq.gz) and loose files in the input root, .fastq or .fastq.gz.
// The sample id is the first directory under the root, or the file name stripped of read suffixes.
def buildFASTQChannel() {
    def input_dir = params.fastq_input_dir
    def inputRoot = java.nio.file.Paths.get(input_dir.toString()).toAbsolutePath().normalize()
    def nested = channel.fromPath("${input_dir}/**/*.{fastq,fastq.gz}", checkIfExists: false)
    def loose  = channel.fromPath("${input_dir}/*.{fastq,fastq.gz}", checkIfExists: false)
    return nested
        .mix(loose)
        .unique { fq -> java.nio.file.Paths.get(fq.toString()).toAbsolutePath().normalize().toString() }
        .map { fq ->
            def rel = inputRoot.relativize(java.nio.file.Paths.get(fq.toString()).toAbsolutePath().normalize())
            def sample_id = rel.getNameCount() > 1 ?
                rel.getName(0).toString() :
                fq.name.replaceAll(/\.(fastq|fq)(\.gz)?$/, '').replaceAll(/(_R?[123](?:_001)?)$/, '')
            [sample_id, fq]
        }
        .groupTuple()
}

def buildValidatedChannel() {
    return channel
        .fromPath("${params.validated_input_dir}/*/", type: 'dir')
        .map { dir -> [dir.name, file("${dir}/*.fastq.gz")] }
        .filter { sid, fqs ->
            def list = fqs instanceof List ? fqs : [fqs]
            !list.isEmpty() && list.any { f -> f.exists() }
        }
}

// Cell Ranger-ready directories (<sample>/*.fastq.gz). Only SRX/SRR/HRX/HRR-named directories are samples.
def dirHasFastq(dir) {
    def gz = file("${dir}/*.fastq.gz")
    def plain = file("${dir}/*.fastq")
    return ((gz instanceof List ? gz : [gz]) + (plain instanceof List ? plain : [plain])).any { f -> f.exists() }
}

// Entry channels are released only after the Cell Ranger check has passed.
def gateChannel(ch, cr_ok) {
    return ch.combine(cr_ok).map { items -> items.take(items.size() - 1) }
}

def buildCellRangerChannel(cohortIds) {
    def input_dir = params.cellranger_input_dir
    channel
        .fromPath("${input_dir}/*/", type: 'dir')
        .filter { dir -> !(dir.name ==~ /^(SR[RXS]|HR[RXS])\d+.*$/) }
        .filter { dir -> dirHasFastq(dir) }
        .subscribe { dir -> log.warn "Skipping directory ${dir.name}: Cell Ranger-ready sample directories must be named like SRX... / SRR... / HRX... / HRR..." }

    return channel
        .fromPath("${input_dir}/*/", type: 'dir')
        .filter { dir -> dir.name ==~ /^(SR[RXS]|HR[RXS])\d+.*$/ }
        .map { dir -> [dir.name, dir] }
        .filter { sid, dir ->
            def ok = dirHasFastq(dir)
            if( !ok ) { log.warn "Skipping sample directory without FASTQ files: ${dir}" }
            ok
        }
        .filter { sid, dir ->
            def keep = cohortIds == null || cohortIds.contains(sid.toString())
            if( !keep ) { log.warn "Dropping ${sid}: not in the cohort of --samples (use --samples all to process every directory)" }
            keep
        }
}

// SRR -> SRX remap: all SRR FASTQs of one experiment travel together under the SRX id; then only the
// experiments of the cohort stay (every other id is reported).
def remapToSrx(ch, groups_json_ch, cohortIds) {
    return ch
        .combine(groups_json_ch)
        .map { sid, fastqs, json_file ->
            def groups = new groovy.json.JsonSlurper().parse(json_file instanceof File ? json_file : new File(json_file.toString()))
            def srr_to_srx = [:]
            groups.each { g -> g.srrs.each { r -> srr_to_srx[r] = g.tracking_id } }
            [srr_to_srx.getOrDefault(sid as String, sid as String), fastqs]
        }
        .groupTuple()
        .map { srx, fastqs_list -> [srx, fastqs_list.flatten()] }
        .filter { srx, fastqs ->
            def keep = cohortIds == null || cohortIds.contains(srx.toString())
            if( !keep ) {
                log.warn "Dropping ${srx}: not in the cohort of --samples (a name that is not an SRX/HRX id, or an SRR whose SRX lookup failed; use --samples all for data outside the cohort)"
            }
            keep
        }
}

// A status event: `sample<TAB>key<TAB>value`.
def evt(sid, key, value) {
    def v = value == null ? '' : value.toString().replace('\t', ' ').replace('\n', ' ')
    return "${sid}\t${key}\t${v}".toString()
}

// ============================================================================
// MAIN WORKFLOW
// ============================================================================
workflow {
    main:
    if( params.start_step == null || params.results_dir == null ) {
        error "Parameter defaults not loaded: run from the repository root, or pass -c <repo>/nextflow.config"
    }
    def step = params.start_step.toString()
    def cohort = loadCohort()
    def cohortIds = cohort == null ? null : (cohort.collect { r -> r.sample_id.toString() } as Set)
    def overrides = loadChemistryOverrides(cohort)
    def rescueIds = (cohort ?: []).findAll { r -> r.whitelist_rescue?.toString()?.toLowerCase() == 'true' }
        .collect { r -> r.sample_id.toString() } as Set
    def noSamples = "No sample is left to process: nothing in the input matches the cohort of --samples. " +
        "For data outside the cohort pass --samples all (and name the sample directories SRX.../HRX... for --start_step cellranger)."

    // Status events are appended to <outdir>/status_events.tsv as they happen; the completion handler in
    // nextflow.config folds them into sample_status.tsv, also when the run fails.
    def events_file = file("${params.outdir}/status_events.tsv")
    events_file.parent.mkdirs()
    events_file.text = ''

    // 0. The Cell Ranger check is the first process; everything below waits for it.
    CHECK_CELLRANGER()
    def cr_ok = CHECK_CELLRANGER.out.ok

    // Input problems surface once Cell Ranger is known to be usable (tests/test_upstream_preflight.py).
    def problem = inputProblem(step, cohort)
    if( problem ) {
        cr_ok.subscribe { ok -> error(problem) }
    }
    else {
        log.info "scforge-release upstream: start_step=${step}, cohort=${cohortIds == null ? 'all' : cohortIds.size() + ' samples'}, outdir=${params.outdir}"

        def study_downloaded_ch = null
        def raw_ids_ch
        def entry_ch = null
        def skip_metadata = false

        if( step == 'study' ) {
            def study_ids = parseStudyIds(cohort)
            log.info "Resolving ${study_ids.size()} study ID(s): ${study_ids.join(', ')}"
            RESOLVE_STUDY(channel.fromList(study_ids).combine(cr_ok).map { sid, ok -> sid })
            AGGREGATE_STUDY_MANIFEST(
                RESOLVE_STUDY.out.study.map { sid, tsv, rpt -> tsv }.collect(),
                RESOLVE_STUDY.out.study.map { sid, tsv, rpt -> rpt }.collect()
            )
            // Only the experiments of the cohort are downloaded.
            def all_records = AGGREGATE_STUDY_MANIFEST.out.records_json.flatMap { rec_file ->
                new groovy.json.JsonSlurper().parse(rec_file instanceof File ? rec_file : new File(rec_file.toString()))
                    .collect { r -> [r, rec_file] }
            }
            def records0 = all_records.filter { r, rec_file ->
                def keep = cohortIds == null || cohortIds.contains(r.experiment_accession as String)
                if( !keep ) { log.warn "Not downloading ${r.experiment_accession}: not in the cohort of --samples" }
                keep
            }
            // (a -stub run resolves nothing, so an empty set is only an error for a real run)
            def records = workflow.stubRun ? records0 : records0.ifEmpty { error(noSamples) }
            DOWNLOAD_FASTQ(records.map { r, rec_file -> [r.experiment_accession as String, rec_file] })
            study_downloaded_ch = DOWNLOAD_FASTQ.out.fastqs.map { srx, fastqs -> [srx, fastqs instanceof List ? fastqs : [fastqs]] }
            raw_ids_ch = records.flatMap { r, rec_file -> (r.runs ?: []).collect { run -> run.run_accession }.findAll { a -> a } }
        }
        else if( step == 'sra' ) {
            entry_ch = gateChannel(buildSRAChannel(), cr_ok)
            raw_ids_ch = entry_ch.map { srr, f -> srr }
        }
        else if( step == 'fastq' ) {
            entry_ch = gateChannel(buildFASTQChannel(), cr_ok)
            raw_ids_ch = entry_ch.map { sid, fqs -> sid }
        }
        else if( step == 'prepare' ) {
            entry_ch = gateChannel(buildValidatedChannel(), cr_ok)
            raw_ids_ch = entry_ch.map { sid, fqs -> sid }
        }
        else {
            entry_ch = gateChannel(buildCellRangerChannel(cohortIds), cr_ok).ifEmpty { error(noSamples) }
            raw_ids_ch = entry_ch.map { sid, dir -> sid }
            skip_metadata = true   // nothing downstream of a Cell Ranger-ready directory needs SRR metadata
        }

        // Status events, folded into sample_status.tsv at the end.
        def status_events = []

        // 1. SRR -> SRX groups (NCBI), once per invocation.
        def groups_json_ch
        if( skip_metadata ) {
            groups_json_ch = channel.value(file("${assetsDir()}/srx_groups_empty.json"))
        }
        else {
            FETCH_SRR_METADATA(raw_ids_ch.collectFile(name: 'sample_ids.txt', newLine: true))
            groups_json_ch = FETCH_SRR_METADATA.out.groups_json.ifEmpty { file("${assetsDir()}/srx_groups_empty.json") }
            status_events.add(groups_json_ch.flatMap { json_file ->
                def lines = []
                new groovy.json.JsonSlurper().parse(json_file instanceof File ? json_file : new File(json_file.toString())).each { g ->
                    def tid = g.tracking_id as String
                    lines.add(evt(tid, 'tracking_id', tid))
                    lines.add(evt(tid, 'srrs', (g.srrs ?: []).join('|')))
                    lines.add(evt(tid, 'gsm', g.gsm ?: ''))
                    lines.add(evt(tid, 'gse', g.gse ?: ''))
                    lines.add(evt(tid, 'expected_srrs', (g.srrs ?: []).join('|')))
                }
                lines
            })
        }

        // 2. Reads -> Cell Ranger-ready FASTQs.
        def final_ch
        if( step == 'cellranger' ) {
            final_ch = entry_ch
        }
        else {
            def prep_input_ch
            if( step == 'study' ) {
                prep_input_ch = study_downloaded_ch
            }
            else if( step == 'sra' ) {
                SRA_EXTRACT(entry_ch)
                prep_input_ch = remapToSrx(SRA_EXTRACT.out.fastqs, groups_json_ch, cohortIds).ifEmpty { error(noSamples) }
            }
            else {
                prep_input_ch = remapToSrx(entry_ch, groups_json_ch, cohortIds).ifEmpty { error(noSamples) }
            }
            if( step != 'prepare' && !isTrue(params.skip_validation) ) {
                VALIDATE_FASTQS(prep_input_ch)
                prep_input_ch = VALIDATE_FASTQS.out.validated
            }
            else if( step != 'prepare' ) {
                log.info "Skipping pre-preparation FASTQ validation (--skip_validation)"
            }
            PREPARE_CELLRANGER(prep_input_ch.map { sid, fqs -> tuple(sid, fqs, overrides.containsKey(sid), rescueIds.contains(sid)) })
            VALIDATE_PREPARED_FASTQS(PREPARE_CELLRANGER.out.prepared_fastqs)
            final_ch = VALIDATE_PREPARED_FASTQS.out.validated_prepared
            final_ch.count().view { n -> "Prepared and validated ${n} samples for Cell Ranger" }
        }

        // 3. Verification against the expected SRRs (non-fatal).
        VERIFY_SRR_COMPLETENESS(final_ch.combine(groups_json_ch))
        status_events.add(VERIFY_SRR_COMPLETENESS.out.verified.flatMap { sample_id, fastq_dir, report_file ->
            def lines = [evt(sample_id, 'prepared', 'true')]
            try {
                def rpt = new groovy.json.JsonSlurper().parse(report_file instanceof File ? report_file : new File(report_file.toString()))
                lines.add(evt(sample_id, 'verify_pass', rpt.verify_pass))
                lines.add(evt(sample_id, 'verify_type', rpt.verify_type ?: ''))
                lines.add(evt(sample_id, 'missing_srrs', (rpt.missing_srrs ?: []).join('|')))
                lines.add(evt(sample_id, 'extra_srrs', (rpt.extra_srrs ?: []).join('|')))
            }
            catch( Exception e ) {
                log.warn "Could not parse verify report for ${sample_id}: ${e.message}"
            }
            lines
        })
        def verified_ch = VERIFY_SRR_COMPLETENESS.out.verified.map { sample_id, fastq_dir, report -> [sample_id, fastq_dir] }

        // 4. Screen, then Cell Ranger.
        if( cellrangerRequested() ) {
            def cellranger_input_ch = verified_ch
            if( isTrue(params.cellranger_screen_inputs) ) {
                SCREEN_CELLRANGER_INPUT(verified_ch)
                def screened_ch = verified_ch
                    .join(SCREEN_CELLRANGER_INPUT.out.report)
                    .map { sample_id, fastq_dir, report_file ->
                        def report = new groovy.json.JsonSlurper().parse(report_file instanceof File ? report_file : new File(report_file.toString()))
                        def pass = report.pass as boolean
                        def reason = report.reason ? report.reason.toString() : (pass ? "ok" : "screen_failed")
                        [sample_id, fastq_dir, pass, reason]
                    }
                status_events.add(screened_ch.flatMap { sample_id, fastq_dir, pass, reason ->
                    [evt(sample_id, 'screen_pass', pass), evt(sample_id, 'screen_reason', reason)]
                })
                screened_ch
                    .filter { sample_id, fastq_dir, pass, reason -> !pass }
                    .subscribe { sample_id, fastq_dir, pass, reason -> log.warn "Skipping Cell Ranger for ${sample_id}: ${reason}" }
                cellranger_input_ch = screened_ch
                    .filter { sample_id, fastq_dir, pass, reason -> pass }
                    .map { sample_id, fastq_dir, pass, reason -> [sample_id, fastq_dir] }
            }
            else {
                status_events.add(cellranger_input_ch.flatMap { sample_id, fastq_dir ->
                    [evt(sample_id, 'screen_pass', true), evt(sample_id, 'screen_reason', 'screening_disabled')]
                })
            }

            // `skip` removes a sample (feature or V(D)J libraries need cellranger multi / vdj, not count).
            status_events.add(cellranger_input_ch
                .filter { sample_id, fastq_dir -> overrides[sample_id] == 'skip' }
                .map { sample_id, fastq_dir ->
                    log.warn "Skipping Cell Ranger for ${sample_id}: chemistry override = skip"
                    evt(sample_id, 'chemistry_skip', true)
                })
            cellranger_input_ch = cellranger_input_ch.filter { sample_id, fastq_dir -> overrides[sample_id] != 'skip' }
            status_events.add(cellranger_input_ch.map { sample_id, fastq_dir -> evt(sample_id, 'cellranger_started', true) })

            CELLRANGER_COUNT(cellranger_input_ch.map { sample_id, fastq_dir -> tuple(sample_id, fastq_dir, overrides[sample_id] ?: 'auto') })
            status_events.add(CELLRANGER_COUNT.out.web_summary.map { sample_id, f -> evt(sample_id, 'cellranger_success', true) })
            CELLRANGER_COUNT.out.web_summary.count().view { n -> "Cell Ranger completed for ${n} samples" }

            WRITE_MANIFEST(
                CELLRANGER_COUNT.out.web_summary.map { sid, f -> sid }
                    .collectFile(name: 'ids.txt', newLine: true, sort: true)
                    .ifEmpty { file("${assetsDir()}/NO_FILE") }
            )

            // 5. HPV UMIs per gene and called cell.
            if( isTrue(params.run_hpv_quantification) ) {
                def hpv_gtf_ch
                if( isSet(params.hpv_genes_gtf) ) {
                    hpv_gtf_ch = channel.value(file(params.hpv_genes_gtf, checkIfExists: true))
                }
                else {
                    hpv_gtf_ch = EXTRACT_HPV_GTF(cr_ok.map { ok -> absPath(params.transcriptome) })
                }
                def no_matrix_placeholder = file("${assetsDir()}/NO_FILE")
                // The BAM and its index are both needed; the called-cell matrix is optional, so left-join it.
                def hpv_bam_ch = CELLRANGER_COUNT.out.bam
                    .join(CELLRANGER_COUNT.out.bam_index)
                    .map { sid, bam, bai -> tuple(sid, [bam, bai]) }
                def hpv_quant_input_ch = hpv_bam_ch
                    .join(CELLRANGER_COUNT.out.filtered_matrix, remainder: true)
                    .filter { sid, bampair, matrix -> bampair != null }
                    .map { sid, bampair, matrix -> tuple(sid, bampair[0], bampair[1], matrix != null ? matrix : no_matrix_placeholder) }
                    .combine(hpv_gtf_ch)
                    .map { sid, bam, bai, matrix, gtf -> tuple(sid, bam, bai, gtf, matrix) }
                QUANTIFY_HPV_GENES(hpv_quant_input_ch)
            }
        }

        // 6. Per-sample status: every event is appended to the events file as it happens.
        status_events.each { c -> c.subscribe { line -> events_file.append(line + '\n') } }
    }
}
