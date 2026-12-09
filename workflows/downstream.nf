/*
 * Downstream: Cell Ranger outputs -> QC -> ambient RNA -> doublets -> merge/normalise -> integration ->
 * clustering -> annotation -> consensus -> HTML report + Seurat export.
 *
 * Takes one Cell Ranger output per sample (the `<sample>/outs/` directories of workflows/upstream.nf, or
 * any directory tree that holds them) and builds the atlas: <outdir>/final_atlas.h5ad plus the
 * BPCells-backed Seurat v5 object <outdir>/final_atlas.rds.
 *
 * Usage:
 *   nextflow run workflows/downstream.nf \
 *       --downstream_cellranger_dir /path/to/upstream_out \
 *       --containers_dir /path/to/containers \
 *       --python_bin /path/to/venv/bin/python \
 *       --outdir /path/to/downstream_out
 *
 * The CellBender and Seurat images are <containers_dir>/cellbender_0.3.0.sif and <containers_dir>/seurat.sif
 * (default containers_dir: <repository>/containers; build them from the recipes there, containers/README.md);
 * --downstream_cellbender_sif and --downstream_seurat_sif name other files.
 *
 * Output: <outdir>/final_atlas.h5ad, <outdir>/final_atlas.rds + final_atlas_bpcells/ + load_atlas_seurat.R,
 * and one directory per stage (01_qc ... 09_consensus, 10_seurat, 10_report), each with figures/ and stats/.
 * See docs/downstream.md.
 *
 * Written in the strict Nextflow syntax: it runs under the default parser and under NXF_SYNTAX_PARSER=v2.
 */

// Default output directory (nextflow.config leaves `outdir` unset because the other workflows have their own).
params.outdir = params.downstream_results_dir

// Helper scripts live in <repo>/bin and import the `scforge` package of <repo> (this file is <repo>/workflows/downstream.nf).
def binDir() { return "${moduleDir}/../bin" }

// A container bind mount needs a path without `..`.
def binAbs() { return absPath(binDir()) }

// Command prefix of a pipeline step: the interpreter of --python_bin with the repository on PYTHONPATH.
def pyCmd(String script) {
    return "env PYTHONPATH=\"${moduleDir}/..:\${PYTHONPATH:-}\" ${params.python_bin} ${binDir()}/${script}"
}

def isSet(value) {
    if( value == null ) { return false }
    def s = value.toString().trim()
    return s && !s.startsWith('<')
}

// The image of a *_sif parameter: that file, else <containers_dir>/<name> (default containers_dir: <repository>/containers).
def imagePath(sifParam, String name) {
    def dir = isSet(params.containers_dir) ? params.containers_dir : "${moduleDir}/../containers"
    return absPath(isSet(sifParam) ? sifParam : "${dir}/${name}")
}
def cellbenderSif() { return imagePath(params.downstream_cellbender_sif, 'cellbender_0.3.0.sif') }
def seuratSif()     { return imagePath(params.downstream_seurat_sif, 'seurat.sif') }

// A boolean parameter: true/false in a config file, but the string 'true'/'false' from the command line under the v2 parser.
def isTrue(value) { return value == true || value?.toString()?.trim()?.toLowerCase() == 'true' }

def absPath(value) { return java.nio.file.Paths.get(value.toString()).toAbsolutePath().normalize().toString() }

// Tasks run in their own directory, so everything the scripts get by path is absolute.
def outRoot() { return absPath(params.outdir) }

// ============================================================================
// INPUT CHECKS AND SAMPLE DISCOVERY
// ============================================================================
// Runs `<python_bin> -c <code>`: [exit status, output]. Status 127 when the interpreter cannot be started.
def probePython(String py, String code) {
    try {
        def proc = new ProcessBuilder([py, '-c', code]).redirectErrorStream(true).start()
        def text = proc.inputStream.text.trim()
        return [proc.waitFor(), text]
    }
    catch( Exception e ) {
        return [127, e.message]
    }
}

// --python_bin runs every step: it must be Python 3.12 or newer and import the packages of the steps (nothing is run in -stub mode).
// Checked on the machine that launches Nextflow, before any job is submitted.
def pythonProblem() {
    if( workflow.stubRun ) { return null }
    def py = params.python_bin.toString()
    def hint = "Set --python_bin to the project interpreter (docs/downstream.md)."
    def ver = probePython(py, 'import sys; print("%d.%d.%d" % sys.version_info[:3])')
    if( ver[0] != 0 || !ver[1] ) {
        return "--python_bin='${py}' cannot be run as a Python interpreter. ${hint}"
    }
    if( probePython(py, 'import sys; sys.exit(0 if sys.version_info[:2] >= (3, 12) else 1)')[0] != 0 ) {
        return "--python_bin='${py}' is Python ${ver[1]}; the steps need Python 3.12 or newer. ${hint}"
    }
    def missing = ['scanpy', 'anndata', 'h5py'].findAll { m -> probePython(py, "import ${m}")[0] != 0 }
    if( missing ) {
        return "--python_bin='${py}' (Python ${ver[1]}) cannot import: ${missing.join(', ')}. ${hint}"
    }
    return null
}

def paramProblem() {
    if( params.downstream_qc_nmads == null ) {
        return "The parameters of nextflow.config are not loaded: run from the repository root or pass -c <repository>/nextflow.config"
    }
    if( !isSet(params.downstream_cellranger_dir) ) {
        return "Parameter --downstream_cellranger_dir must be set: the directory that holds the Cell Ranger outputs (<sample>/outs/filtered_feature_bc_matrix), e.g. the --outdir of workflows/upstream.nf"
    }
    if( !file(params.downstream_cellranger_dir).isDirectory() ) {
        return "--downstream_cellranger_dir is not a directory: ${params.downstream_cellranger_dir}"
    }
    if( params.downstream_ambient_method == 'cellbender' && !workflow.stubRun ) {
        if( !file(cellbenderSif()).isFile() ) {
            return "--downstream_ambient_method cellbender needs --downstream_cellbender_sif (the CellBender image; default <containers_dir>/cellbender_0.3.0.sif, built from containers/cellbender.def, see containers/README.md): ${cellbenderSif()}"
        }
    }
    if( isTrue(params.downstream_export_seurat) && !workflow.stubRun ) {
        if( !file(seuratSif()).isFile() ) {
            return "--downstream_export_seurat needs --downstream_seurat_sif (the Seurat + BPCells image; default <containers_dir>/seurat.sif, built from containers/seurat.def, see containers/README.md), or pass --downstream_export_seurat false: ${seuratSif()}"
        }
    }
    def spec = (params.downstream_samples ?: 'all').toString().trim()
    if( (spec.contains('/') || spec ==~ /(?i).*\.(tsv|csv|txt)$/) && !file(spec).isFile() ) {
        return "--downstream_samples file not found: ${spec} (use 'all', a comma-separated list of sample ids, or a file with one id per line)"
    }
    if( isSet(params.downstream_sample_metadata) && !file(params.downstream_sample_metadata).isFile() ) {
        return "--downstream_sample_metadata is not a file: ${params.downstream_sample_metadata}"
    }
    return null
}

// Sample ids of --downstream_samples: 'all' (null: no filter), a file (one id per line, as assets/atlas_samples.txt, or a TSV/CSV
// with a sample_id column) or a comma-separated list.
def requestedSamples() {
    def spec = (params.downstream_samples ?: 'all').toString().trim()
    if( spec == '' || spec == 'all' ) { return null }
    def f = file(spec)
    if( f.isFile() ) {
        def lines = f.readLines().collect { l -> l.trim() }.findAll { l -> l && !l.startsWith('#') }
        if( lines && lines[0].split(/[\t,]/).collect { c -> c.trim() }.contains('sample_id') ) {
            def cols = lines[0].split(/[\t,]/).collect { c -> c.trim() }
            def idx = cols.indexOf('sample_id')
            def rows = lines.drop(1).collect { l -> l.split(/[\t,]/, -1).collect { c -> c.trim() } }
            return rows.collect { r -> r[idx] }.findAll { v -> v }
        }
        return lines.collect { l -> l.split(/[\t,]/)[0].trim() }.findAll { v -> v }
    }
    return spec.split(',').collect { v -> v.trim() }.findAll { v -> v }
}

// [sample_id, sample_root] of every `<root>/<sample>/outs/filtered_feature_bc_matrix` below the input directory
// (the layouts of workflows/upstream.nf, a merged release tree and a plain <dir>/<sample>/outs all match).
def discoverSamples() {
    def hits = file("${params.downstream_cellranger_dir}/**/filtered_feature_bc_matrix", type: 'dir')
    def dirs = (hits instanceof List ? hits : [hits]).findAll { d -> d != null && d.parent.name == 'outs' }
    def byId = [:]
    dirs.sort { d -> d.toString() }.each { d ->
        def root = d.parent.parent
        if( byId.containsKey(root.name) ) {
            log.warn "Several Cell Ranger outputs for ${root.name}; using ${byId[root.name]}, ignoring ${root}"
        }
        else {
            byId[root.name] = root
        }
    }
    return byId
}

// ============================================================================
// PROCESS: LOAD AND QC (per sample)
// ============================================================================
process LOAD_AND_QC {
    tag "${sample_id}"
    label 'low_memory'
    // Per-sample best-effort: retry transient failures, then DROP the sample
    // (don't terminate the whole cohort over one bad input).
    errorStrategy { task.attempt <= 2 ? 'retry' : 'ignore' }
    maxRetries 2

    publishDir path: { "${params.outdir}/01_qc/${sample_id}" }, mode: params.publish_mode, pattern: "*.h5ad"
    publishDir "${params.outdir}/01_qc", mode: 'copy', pattern: "figures/**"
    publishDir "${params.outdir}/01_qc", mode: 'copy', pattern: "stats/**"

    input:
    tuple val(sample_id), path(cellranger_out)

    output:
    // optional: a sample that loses ALL cells to adaptive QC writes NO h5ad
    // (01_load_and_qc exits 0 without emitting it). It then naturally leaves
    // the channel and the inner join at AMBIENT_RNA drops it, without aborting the run.
    tuple val(sample_id), path("${sample_id}_qc.h5ad"), emit: h5ad, optional: true
    // The before-checkpoint must be declared: publishDir only publishes declared outputs.
    path("${sample_id}_qc.pre_qc.h5ad"), emit: pre_qc, optional: true
    path("figures/**"), emit: figures, optional: true
    path("stats/**"), emit: stats, optional: true

    script:
    """
    ${pyCmd('01_load_and_qc.py')} \\
        --sample-id ${sample_id} \\
        --cellranger-dir ${cellranger_out} \\
        --output ${sample_id}_qc.h5ad \\
        --nmads ${params.downstream_qc_nmads} \\
        --min-genes ${params.downstream_qc_min_genes} \\
        --min-counts ${params.downstream_qc_min_counts} \\
        --max-mito ${params.downstream_qc_max_mito} \\
        --results-dir .
    """

    stub:
    """
    touch ${sample_id}_qc.h5ad
    """
}

// ============================================================================
// PROCESS: AMBIENT RNA REMOVAL (per sample)
// ============================================================================
// CellBender runs inside its container on a GPU (about 25-90 min per sample; on a CPU it is ~35 h per
// sample), hence the `gpu` label of AMBIENT_RNA. Resources escalate per attempt (conf/base.config): a large
// sample that exceeds the 2 h first attempt retries with 4 h, then 6 h.
// AMBIENT_RNA_CPU is the same step for runs that use no GPU (--downstream_ambient_method none, or
// --downstream_cellbender_cuda false): a process label cannot depend on a parameter, so these runs use this
// twin, which the GPU settings of a site config do not match.
def ambientScript(String sample_id, String qc_h5ad, String cellranger_out, boolean cuda) {
    def cudaFlag = cuda ? "--cuda" : ""
    def sifFlag = (params.downstream_ambient_method == 'cellbender' || isSet(params.downstream_cellbender_sif)) ? "--cellbender-sif ${cellbenderSif()}" : ""
    return """
    ${pyCmd('02_ambient_rna.py')} \\
        --sample-id ${sample_id} \\
        --input ${qc_h5ad} \\
        --cellranger-dir ${cellranger_out} \\
        --output ${sample_id}_ambient.h5ad \\
        --results-dir . \\
        --ambient-method ${params.downstream_ambient_method} \\
        ${sifFlag} \\
        --cellbender-epochs ${params.downstream_cellbender_epochs} \\
        ${cudaFlag}
    """
}

// Whether step 02 runs CellBender on a GPU.
def gpuAmbient() { return params.downstream_ambient_method == 'cellbender' && isTrue(params.downstream_cellbender_cuda) }

process AMBIENT_RNA {
    tag "${sample_id}"
    label 'gpu'
    // Per-sample best-effort: retry (escalating time and memory), then DROP the sample.
    errorStrategy { task.attempt <= 3 ? 'retry' : 'ignore' }
    maxRetries 3

    publishDir path: { "${params.outdir}/02_ambient/${sample_id}" }, mode: params.publish_mode, pattern: "*.h5ad"
    publishDir "${params.outdir}/02_ambient", mode: 'copy', pattern: "figures/**"
    publishDir "${params.outdir}/02_ambient", mode: 'copy', pattern: "stats/**"

    input:
    tuple val(sample_id), path(qc_h5ad), path(cellranger_out)

    output:
    tuple val(sample_id), path("${sample_id}_ambient.h5ad"), emit: h5ad
    path("${sample_id}_ambient.pre_ambient.h5ad"), emit: pre_ambient, optional: true
    path("figures/**"), emit: figures, optional: true
    path("stats/**"), emit: stats, optional: true

    script:
    ambientScript(sample_id, qc_h5ad.toString(), cellranger_out.toString(), true)

    stub:
    """
    touch ${sample_id}_ambient.h5ad
    """
}

process AMBIENT_RNA_CPU {
    tag "${sample_id}"
    label 'low_memory'
    errorStrategy { task.attempt <= 3 ? 'retry' : 'ignore' }
    maxRetries 3

    publishDir path: { "${params.outdir}/02_ambient/${sample_id}" }, mode: params.publish_mode, pattern: "*.h5ad"
    publishDir "${params.outdir}/02_ambient", mode: 'copy', pattern: "figures/**"
    publishDir "${params.outdir}/02_ambient", mode: 'copy', pattern: "stats/**"

    input:
    tuple val(sample_id), path(qc_h5ad), path(cellranger_out)

    output:
    tuple val(sample_id), path("${sample_id}_ambient.h5ad"), emit: h5ad
    path("${sample_id}_ambient.pre_ambient.h5ad"), emit: pre_ambient, optional: true
    path("figures/**"), emit: figures, optional: true
    path("stats/**"), emit: stats, optional: true

    script:
    ambientScript(sample_id, qc_h5ad.toString(), cellranger_out.toString(), false)

    stub:
    """
    touch ${sample_id}_ambient.h5ad
    """
}

// ============================================================================
// PROCESS: DOUBLET DETECTION (per sample)
// ============================================================================
process DOUBLET_DETECT {
    tag "${sample_id}"
    label 'low_memory'
    // Per-sample best-effort: retry transient failures, then DROP the sample.
    errorStrategy { task.attempt <= 2 ? 'retry' : 'ignore' }
    maxRetries 2

    publishDir path: { "${params.outdir}/03_doublets/${sample_id}" }, mode: params.publish_mode, pattern: "*.h5ad"
    publishDir "${params.outdir}/03_doublets", mode: 'copy', pattern: "figures/**"
    publishDir "${params.outdir}/03_doublets", mode: 'copy', pattern: "stats/**"

    input:
    tuple val(sample_id), path(ambient_h5ad)

    output:
    tuple val(sample_id), path("${sample_id}_doublets.h5ad"), emit: h5ad
    path("${sample_id}_doublets.pre_doublet_filter.h5ad"), emit: pre_doublet, optional: true
    path("figures/**"), emit: figures, optional: true
    path("stats/**"), emit: stats, optional: true

    script:
    // Scrublet works on the RAW counts (counts_raw), never on the smoothed ambient-corrected layer.
    def use_solo = isTrue(params.downstream_doublet_use_solo) ? "--use-solo" : ""
    """
    ${pyCmd('03_doublet_detection.py')} \\
        --sample-id ${sample_id} \\
        --input ${ambient_h5ad} \\
        --output ${sample_id}_doublets.h5ad \\
        ${use_solo} \\
        --expected-doublet-rate ${params.downstream_doublet_expected_rate} \\
        --results-dir .
    """

    stub:
    """
    touch ${sample_id}_doublets.h5ad
    """
}

// ============================================================================
// PROCESS: MERGE AND NORMALIZE (all samples combined)
// ============================================================================
process MERGE_AND_NORMALIZE {
    label 'high_memory'

    publishDir "${params.outdir}/04_normalize", mode: params.publish_mode, pattern: "*.h5ad"
    publishDir "${params.outdir}/04_normalize", mode: 'copy', pattern: "figures/**"
    publishDir "${params.outdir}/04_normalize", mode: 'copy', pattern: "stats/**"

    input:
    path(h5ad_files)
    path(sample_metadata, stageAs: "sample_metadata.csv")

    output:
    path("merged_normalized.h5ad"), emit: h5ad
    path("figures/**"), emit: figures, optional: true
    path("stats/**"), emit: stats, optional: true

    script:
    """
    ${pyCmd('04_normalize_hvg.py')} \\
        --input-files ${h5ad_files.join(' ')} \\
        --metadata sample_metadata.csv \\
        --output merged_normalized.h5ad \\
        --n-top-genes ${params.downstream_hvg_n_genes} \\
        --n-pcs ${params.downstream_n_pcs} \\
        --results-dir .
    """

    stub:
    """
    touch merged_normalized.h5ad
    """
}

// ============================================================================
// PROCESS: INTEGRATION (Harmony + scVI + scANVI)
// ============================================================================
process INTEGRATE {
    label 'gpu'

    publishDir "${params.outdir}/05_integrate", mode: params.publish_mode, pattern: "*.h5ad"
    publishDir "${params.outdir}/05_integrate", mode: 'copy', pattern: "figures/**"
    publishDir "${params.outdir}/05_integrate", mode: 'copy', pattern: "stats/**"

    input:
    path(normalized_h5ad)

    output:
    path("integrated.h5ad"), emit: h5ad
    path("figures/**"), emit: figures, optional: true
    path("stats/**"), emit: stats, optional: true

    script:
    """
    ${pyCmd('05_integrate.py')} \\
        --input ${normalized_h5ad} \\
        --output integrated.h5ad \\
        --methods ${params.downstream_integration_methods} \\
        --batch-key ${params.downstream_batch_key} \\
        --n-latent ${params.downstream_scvi_n_latent} \\
        --n-epochs ${params.downstream_scvi_n_epochs} \\
        --checkpoint-dir ${outRoot()}/05_integrate/checkpoint \\
        --results-dir .
    """

    stub:
    """
    touch integrated.h5ad
    """
}

// ============================================================================
// PROCESS: INTEGRATION EVALUATION (scIB metrics)
// ============================================================================
process INTEGRATION_EVAL {
    label 'high_memory'

    publishDir "${params.outdir}/06_integration_eval", mode: params.publish_mode, pattern: "*.h5ad"
    publishDir "${params.outdir}/06_integration_eval", mode: 'copy', pattern: "figures/**"
    publishDir "${params.outdir}/06_integration_eval", mode: 'copy', pattern: "stats/**"

    input:
    path(integrated_h5ad)

    output:
    path("best_integration.h5ad"), emit: h5ad
    path("figures/**"), emit: figures, optional: true
    path("stats/**"), emit: stats, optional: true

    script:
    """
    ${pyCmd('06_integration_eval.py')} \\
        --input ${integrated_h5ad} \\
        --output best_integration.h5ad \\
        --batch-key ${params.downstream_batch_key} \\
        --label-key '' \\
        --results-dir .
    """

    stub:
    """
    touch best_integration.h5ad
    """
}

// ============================================================================
// PROCESS: INTEGRATION BENCHMARK (06b), REPORT-ONLY full scIB vs consensus_coarse
// ============================================================================
// Post-consensus LEAF: computes the full scIB panel against the first real biological label
// (consensus_coarse, from step 09) for every embedding, and flags whether step 06's label-free selection
// agrees. It never writes an h5ad or X_integrated, so it cannot change the pipeline object. The report
// (step 10) finds its stats and figures on disk.
process INTEGRATION_BENCHMARK {
    label 'high_memory'

    publishDir "${params.outdir}/06b_integration_benchmark", mode: 'copy', pattern: "figures/**"
    publishDir "${params.outdir}/06b_integration_benchmark", mode: 'copy', pattern: "stats/**"

    input:
    path(consensus_h5ad)

    output:
    path("figures/**"), emit: figures, optional: true
    path("stats/**"), emit: stats, optional: true
    val('06b'), emit: done   // ordering token so COMPILE_REPORT waits

    script:
    """
    ${pyCmd('06b_integration_benchmark.py')} \\
        --input ${consensus_h5ad} \\
        --batch-key ${params.downstream_batch_key} \\
        --label-key ${params.downstream_label_key} \\
        --selected-method-file ${outRoot()}/06_integration_eval/stats/scib_selected_method.txt \\
        --results-dir .
    """

    stub:
    """
    mkdir -p stats
    echo stub > stats/stub.txt
    """
}

// ============================================================================
// PROCESS: CLUSTERING (Leiden multi-resolution)
// ============================================================================
process CLUSTER {
    label 'high_memory'

    publishDir "${params.outdir}/07_cluster", mode: params.publish_mode, pattern: "*.h5ad"
    publishDir "${params.outdir}/07_cluster", mode: 'copy', pattern: "figures/**"
    publishDir "${params.outdir}/07_cluster", mode: 'copy', pattern: "stats/**"

    input:
    path(integrated_h5ad)

    output:
    path("clustered.h5ad"), emit: h5ad
    path("figures/**"), emit: figures, optional: true
    path("stats/**"), emit: stats, optional: true

    script:
    """
    ${pyCmd('07_cluster.py')} \\
        --input ${integrated_h5ad} \\
        --output clustered.h5ad \\
        --resolutions ${params.downstream_leiden_resolutions} \\
        --n-neighbors ${params.downstream_n_neighbors} \\
        --results-dir .
    """

    stub:
    """
    touch clustered.h5ad
    """
}

// ============================================================================
// PROCESS: CELLTYPIST ANNOTATION
// ============================================================================
process CELLTYPIST {
    label 'high_memory'

    publishDir "${params.outdir}/08_annotate/celltypist", mode: params.publish_mode, pattern: "*.h5ad"
    publishDir "${params.outdir}/08_annotate/celltypist", mode: 'copy', pattern: "figures/**"
    publishDir "${params.outdir}/08_annotate/celltypist", mode: 'copy', pattern: "stats/**"

    input:
    path(clustered_h5ad)

    output:
    path("celltypist_annotated.h5ad"), emit: h5ad
    path("figures/**"), emit: figures, optional: true
    path("stats/**"), emit: stats, optional: true

    script:
    // Use ONLY the dedicated CellTypist .pkl param. Do NOT fall back to downstream_hnscc_reference: that is the
    // popV labelled-reference .h5ad, and feeding it to celltypist Model.load() fails (different artifact type).
    // When present this model is the PRIMARY whole-object classifier (08_annotate.py); see docs/celltypist_model.md.
    def hnscc_ref = isSet(params.downstream_celltypist_model) ? "--hnscc-reference ${params.downstream_celltypist_model}" : ""
    """
    ${pyCmd('08_annotate.py')} \\
        --method celltypist \\
        --input ${clustered_h5ad} \\
        --output celltypist_annotated.h5ad \\
        ${hnscc_ref} \\
        --results-dir .
    """

    stub:
    """
    touch celltypist_annotated.h5ad
    """
}

// ============================================================================
// PROCESS: POPV ANNOTATION
// ============================================================================
process POPV {
    label 'gpu'

    publishDir "${params.outdir}/08_annotate/popv", mode: params.publish_mode, pattern: "*.h5ad"
    publishDir "${params.outdir}/08_annotate/popv", mode: 'copy', pattern: "figures/**"
    publishDir "${params.outdir}/08_annotate/popv", mode: 'copy', pattern: "stats/**"

    input:
    path(clustered_h5ad)

    output:
    path("popv_annotated.h5ad"), emit: h5ad
    path("figures/**"), emit: figures, optional: true
    path("stats/**"), emit: stats, optional: true

    script:
    def hnscc_ref = isSet(params.downstream_hnscc_reference) ? "--hnscc-reference ${params.downstream_hnscc_reference}" : ""
    """
    ${pyCmd('08_annotate.py')} \\
        --method popv \\
        --input ${clustered_h5ad} \\
        --output popv_annotated.h5ad \\
        ${hnscc_ref} \\
        --results-dir .
    """

    stub:
    """
    touch popv_annotated.h5ad
    """
}

// ============================================================================
// PROCESS: MARKER SCORING ANNOTATION
// ============================================================================
// high_memory: scoring the 1.59 M-cell atlas needs the high-memory size, and
// it feeds CONSENSUS (required), like the sibling annotation steps.
process MARKER_SCORE {
    label 'high_memory'

    publishDir "${params.outdir}/08_annotate/marker_score", mode: params.publish_mode, pattern: "*.h5ad"
    publishDir "${params.outdir}/08_annotate/marker_score", mode: 'copy', pattern: "figures/**"
    publishDir "${params.outdir}/08_annotate/marker_score", mode: 'copy', pattern: "stats/**"

    input:
    path(clustered_h5ad)

    output:
    path("marker_annotated.h5ad"), emit: h5ad
    path("figures/**"), emit: figures, optional: true
    path("stats/**"), emit: stats, optional: true

    script:
    """
    ${pyCmd('08_annotate.py')} \\
        --method marker_score \\
        --marker-unknown-gate ${params.downstream_marker_unknown_gate} \\
        --input ${clustered_h5ad} \\
        --output marker_annotated.h5ad \\
        --results-dir .
    """

    stub:
    """
    touch marker_annotated.h5ad
    """
}

// ============================================================================
// PROCESS: CONSENSUS LABEL ASSIGNMENT
// ============================================================================
// Loads THREE full annotated h5ads (celltypist + popV + marker) at once to reconcile labels, so it
// takes the high-memory size.
process CONSENSUS {
    label 'high_memory'

    publishDir "${params.outdir}", mode: params.publish_mode, pattern: "consensus.h5ad", saveAs: { name -> 'final_atlas.h5ad' }
    publishDir "${params.outdir}/09_consensus", mode: 'copy', pattern: "figures/**"
    publishDir "${params.outdir}/09_consensus", mode: 'copy', pattern: "stats/**"

    input:
    path(celltypist_h5ad)
    path(popv_h5ad)
    path(marker_h5ad)

    output:
    path("consensus.h5ad"), emit: h5ad
    path("figures/**"), emit: figures, optional: true
    path("stats/**"), emit: stats, optional: true

    script:
    """
    ${pyCmd('09_consensus.py')} \\
        --celltypist ${celltypist_h5ad} \\
        --popv ${popv_h5ad} \\
        --marker-score ${marker_h5ad} \\
        --output consensus.h5ad \\
        --results-dir .
    """

    stub:
    """
    touch consensus.h5ad
    """
}

// ============================================================================
// PROCESS: SEURAT EXPORT (BPCells-backed Seurat v5 object, default ON)
// ============================================================================
// Emits `final_atlas.rds` next to the atlas so R/Seurat users can load it with a single readRDS(). The atlas
// has 3.59 B nonzeros (more than R's dgCMatrix int32 pointer limit), so counts/data are memory-mapped from an
// on-disk companion directory `final_atlas_bpcells/` that MUST ship with the .rds. Two stages:
//   1. export_seurat.py (python)  -> lightweight bundle (metadata/reductions/...)
//   2. build_seurat_rds.R (container) -> BPCells streams counts/data from the h5ad, assembles a Seurat v5
//      object, saveRDS.
process EXPORT_SEURAT {
    label 'high_memory'

    publishDir "${params.outdir}", mode: params.publish_mode, pattern: "final_atlas*"
    publishDir "${params.outdir}", mode: 'copy', pattern: "load_atlas_seurat.R"
    publishDir "${params.outdir}/10_seurat", mode: 'copy', pattern: "seurat_bundle/manifest.json", saveAs: { name -> 'manifest.json' }

    input:
    path(consensus_h5ad)

    output:
    path("final_atlas.rds"), emit: rds
    path("final_atlas_bpcells"), emit: bpcells
    path("load_atlas_seurat.R"), emit: loader
    path("seurat_bundle/manifest.json"), emit: manifest, optional: true

    when:
    isTrue(params.downstream_export_seurat)

    script:
    """
    set -euo pipefail

    # stage 1: lightweight Seurat-import bundle (metadata/reductions/features)
    ${pyCmd('export_seurat.py')} \\
        --input ${consensus_h5ad} \\
        --out-dir seurat_bundle

    # stage 2: BPCells-backed Seurat v5 object, assembled inside the container.
    # BPCells reads counts/data straight from the staged h5ad; bind its real directory
    # (the staged path is a symlink into another work dir) and the working directory.
    H5=\$(readlink -f ${consensus_h5ad})
    apptainer exec --cleanenv \\
        -B "\$(dirname "\$H5")" -B "\$PWD" -B "${binAbs()}" \\
        ${seuratSif()} \\
        Rscript ${binAbs()}/build_seurat_rds.R \\
            --bundle seurat_bundle \\
            --output final_atlas.rds \\
            --h5ad "\$H5" \\
            --project "${params.downstream_seurat_project}"

    # Ship the loader next to the object: the .rds embeds a BPCells path, so a bare readRDS() breaks after
    # publishing; load_atlas_seurat.R re-points to the local final_atlas_bpcells/ (published as a sibling).
    cp ${binAbs()}/load_atlas_seurat.R load_atlas_seurat.R
    """

    stub:
    """
    mkdir -p final_atlas_bpcells seurat_bundle
    touch final_atlas.rds load_atlas_seurat.R final_atlas_bpcells/stub
    echo '{}' > seurat_bundle/manifest.json
    """
}

// ============================================================================
// PROCESS: COMPILE HTML REPORT
// ============================================================================
// high_memory: report generation on the 1.59 M-cell atlas needs the same memory as
// MARKER_SCORE, and a failure in the last stage is costly.
process COMPILE_REPORT {
    label 'high_memory'

    publishDir "${params.outdir}/10_report", mode: 'copy'

    input:
    path(consensus_h5ad)
    // stageAs (not val): Nextflow materialises the results tree before the task runs, so reads cannot race an
    // in-progress publishDir copy. It stages by symlink (no large copy). The report reads per-stage stats
    // and per-sample n_obs from here.
    path(results_dir, stageAs: "pipeline_results")
    val(bench_done)   // ordering token from INTEGRATION_BENCHMARK (06b): its stats and figures are on disk before the report

    output:
    path("downstream_report.html"), emit: report
    // The whole stats/ subdir: the report writes cell_attrition_summary.csv, software_versions.json and
    // run_parameters.json there, and publishDir publishes only declared outputs.
    path("stats/**"), emit: stats, optional: true

    script:
    """
    ${pyCmd('10_compile_report.py')} \\
        --consensus ${consensus_h5ad} \\
        --results-dir pipeline_results \\
        --output downstream_report.html
    """

    stub:
    """
    echo '<html/>' > downstream_report.html
    """
}

// ============================================================================
// MAIN WORKFLOW
// ============================================================================
workflow {
    main:
    def problem = paramProblem() ?: pythonProblem()
    if( problem ) {
        error(problem)
    }

    def found = discoverSamples()
    def wanted = requestedSamples()
    if( wanted != null ) {
        def missing = wanted.findAll { s -> !found.containsKey(s) }
        if( missing ) {
            error("--downstream_samples names ${missing.size()} sample(s) with no Cell Ranger output below ${params.downstream_cellranger_dir}: ${missing.take(10).join(', ')}${missing.size() > 10 ? ', ...' : ''}")
        }
        found = found.findAll { sid, root -> wanted.contains(sid) }
    }
    if( found.isEmpty() ) {
        error("No Cell Ranger output found below ${params.downstream_cellranger_dir}: expected <sample>/outs/filtered_feature_bc_matrix")
    }
    // CellBender reads the raw (unfiltered) matrix: name the samples that lack it now, not after three failed attempts each.
    if( params.downstream_ambient_method == 'cellbender' ) {
        def noRaw = found.findAll { sid, root -> !file("${root}/outs/raw_feature_bc_matrix.h5").isFile() }.collect { sid, root -> sid }
        if( noRaw ) {
            error("--downstream_ambient_method cellbender needs outs/raw_feature_bc_matrix.h5, missing for ${noRaw.size()} sample(s): ${noRaw.take(10).join(', ')}${noRaw.size() > 10 ? ', ...' : ''} (use --downstream_ambient_method none to skip ambient correction)")
        }
    }
    log.info "scforge-release downstream: ${found.size()} samples from ${params.downstream_cellranger_dir}, outdir=${params.outdir}"

    // The report reads the published results tree, so the directory must exist when the run starts.
    file(params.outdir).mkdirs()

    def cr_samples_ch = channel.fromList(found.collect { sid, root -> tuple(sid, root) })

    // Per-sample parallel steps
    LOAD_AND_QC(cr_samples_ch)

    def ambient_ch
    if( gpuAmbient() ) {
        AMBIENT_RNA(LOAD_AND_QC.out.h5ad.join(cr_samples_ch, by: 0))
        ambient_ch = AMBIENT_RNA.out.h5ad
    }
    else {
        AMBIENT_RNA_CPU(LOAD_AND_QC.out.h5ad.join(cr_samples_ch, by: 0))
        ambient_ch = AMBIENT_RNA_CPU.out.h5ad
    }

    DOUBLET_DETECT(ambient_ch)

    // Sample metadata file (if provided, else a header-only table)
    def metadata_ch = isSet(params.downstream_sample_metadata)
        ? channel.fromPath(params.downstream_sample_metadata)
        : channel.of("sample_id\n").collectFile(name: "sample_metadata.csv")

    // Collect all per-sample h5ad files and merge
    MERGE_AND_NORMALIZE(
        DOUBLET_DETECT.out.h5ad
            .ifEmpty { error("No sample is left after QC, ambient RNA removal and doublet detection: every sample was dropped (see the process errors above and in .nextflow.log); no atlas can be built") }
            .toSortedList { x, y -> x[0] <=> y[0] }       // by sample id: the cell order of the atlas does not depend on which task finished first
            .map { items -> items.collect { item -> item[1] } },
        metadata_ch.first()
    )

    // Integration, then evaluate the embeddings and select the best
    INTEGRATE(MERGE_AND_NORMALIZE.out.h5ad)
    INTEGRATION_EVAL(INTEGRATE.out.h5ad)

    // Clustering on the best integration
    CLUSTER(INTEGRATION_EVAL.out.h5ad)

    // Three annotation methods in parallel, then reconcile
    CELLTYPIST(CLUSTER.out.h5ad)
    POPV(CLUSTER.out.h5ad)
    MARKER_SCORE(CLUSTER.out.h5ad)

    CONSENSUS(
        CELLTYPIST.out.h5ad,
        POPV.out.h5ad,
        MARKER_SCORE.out.h5ad
    )

    // Single-item cohort consensus -> a VALUE channel so several leaves (06b, Seurat export, report)
    // can each read it without consuming a queue.
    def consensus_ch = CONSENSUS.out.h5ad

    // Seurat export (LEAF; default ON): BPCells-backed Seurat v5 object next to the atlas.
    EXPORT_SEURAT(consensus_ch)

    // 06b: report-only post-consensus scIB benchmark (LEAF; never feeds step 07 or the selection)
    INTEGRATION_BENCHMARK(consensus_ch)

    // Full HTML report, ordered after 06b so the report can include the benchmark section found on disk.
    COMPILE_REPORT(
        consensus_ch,
        channel.fromPath(params.outdir, type: 'dir').first(),
        INTEGRATION_BENCHMARK.out.done
    )
}
