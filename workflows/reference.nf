/*
 * Hybrid reference: GRCh38 (10x GRCh38-2024-A, GENCODE v44) + 8 HPV genomes.
 *
 * Builds one Cell Ranger reference (`cellranger mkref` layout) with the human
 * base plus one contig per HPV type listed in assets/hpv_types.tsv. For each
 * type the sequence AND the annotation come from the SAME PaVE GFF (its embedded
 * ##FASTA), so coordinates always match. The last step re-checks every chrHPV*
 * contig by SEQUENCE against the NCBI genome of its type (k-mer Jaccard), so a
 * mislabelled contig fails the build. The reference is copied to <outdir> only
 * after both the assessment and the strain verification have passed.
 *
 * Usage:
 *   nextflow run workflows/reference.nf \
 *       --human_refdata /path/to/refdata-gex-GRCh38-2024-A \
 *       --pave_gff_dir  /path/to/pave_gffs \
 *       --cellranger_path /path/to/cellranger-x.y.z \
 *       --outdir /path/to/out
 *
 * Output: <outdir>/GRCh38_HPV/ (Cell Ranger reference), <outdir>/qc/, <outdir>/artifacts/hpv/,
 * <outdir>/build_manifest.json (written last).
 * See docs/reference.md.
 */

// Default output directory (nextflow.config leaves `outdir` unset because the other workflows have their own).
params.outdir = "${params.results_dir}/reference"

// Helper scripts live in <repo>/bin (this file is <repo>/workflows/reference.nf).
def binDir() { return "${moduleDir}/../bin" }

def requireParam(String name, value) {
    if( !value || value.toString().startsWith('<') ) {
        error "Missing required parameter --${name} (see docs/reference.md)"
    }
    return value.toString()
}

workflow REFERENCE {
    main:
    if( !params.genome_name || !params.outdir ) {
        error "Parameter defaults not loaded: run from the repository root, or pass -c <repo>/nextflow.config"
    }
    def refdata  = requireParam('human_refdata', params.human_refdata)
    def paveDir  = requireParam('pave_gff_dir', params.pave_gff_dir)
    def typesTsv = file(params.hpv_types_tsv ?: "${moduleDir}/../assets/hpv_types.tsv", checkIfExists: true)

    def humanFasta = file("${refdata}/fasta/genome.fa", checkIfExists: true)
    def humanGtf   = file("${refdata}/genes/genes.gtf")
    if( !humanGtf.exists() ) {
        humanGtf = file("${refdata}/genes/genes.gtf.gz", checkIfExists: true)
    }

    // One row per HPV type: type, contig, pave_id, genbank.
    def types = typesTsv.splitCsv(header: true, sep: '\t')
    if( types.isEmpty() ) { error "No HPV types in ${typesTsv}" }
    def contigs = types.collect { it.contig }.join(',')

    hpv_inputs = Channel.fromList(types).map { t ->
        tuple(t.type, t.contig, file("${paveDir}/${t.pave_id}.gff", checkIfExists: true))
    }

    PREP_HPV(hpv_inputs)
    // Sorted by contig name so the merged reference is identical from run to run.
    hpv_fastas = PREP_HPV.out.fasta.toSortedList { it.name }
    hpv_gtfs   = PREP_HPV.out.gtf.toSortedList { it.name }

    hybrid_fasta = MERGE_FASTAS(humanFasta, hpv_fastas)
    hybrid_gtf   = MERGE_GTFS(humanGtf, hpv_gtfs)

    VALIDATE_FASTA(hybrid_fasta, contigs)
    VALIDATE_GTF(hybrid_gtf, contigs)

    // mkref only starts once both validators have passed.
    reference = CELLRANGER_MKREF(
        hybrid_fasta.combine(VALIDATE_FASTA.out).combine(VALIDATE_GTF.out).map { fa, q1, q2 -> fa },
        hybrid_gtf
    )
    ASSESS_REFERENCE(reference, contigs)

    offline = params.verify_offline_cache ? file(params.verify_offline_cache, checkIfExists: true) : file('NO_FILE')
    VERIFY_HPV_STRAINS(reference, typesTsv, contigs, offline)

    // The reference reaches <outdir> only once BOTH checks have passed (a failing
    // process stops the run before this step), then the manifest marks completion.
    PUBLISH_REFERENCE(reference, VERIFY_HPV_STRAINS.out.json, ASSESS_REFERENCE.out)

    def refMeta = file("${refdata}/reference.json")
    CREATE_MANIFEST(
        typesTsv,
        VERIFY_HPV_STRAINS.out.json,
        ASSESS_REFERENCE.out,
        refMeta.exists() ? refMeta : file('NO_FILE'),
        file(refdata).name,
        PUBLISH_REFERENCE.out
    )

    emit:
    reference    = PUBLISH_REFERENCE.out
    verification = VERIFY_HPV_STRAINS.out.json
}

workflow {
    log.info "scforge-release: hybrid GRCh38 + HPV reference -> ${params.outdir}/${params.genome_name}"
    REFERENCE()
}

// ---------------------------------------------------------------------------
// Per-HPV-type preparation: sequence + annotation from the SAME PaVE GFF
// ---------------------------------------------------------------------------

process PREP_HPV {
    tag "${type}"
    publishDir "${params.outdir}/artifacts/hpv", mode: 'copy', overwrite: true

    input:
    tuple val(type), val(contig), path(gff)

    output:
    path("${contig}.fa"),  emit: fasta
    path("${contig}.gtf"), emit: gtf

    script:
    """
    set -euo pipefail
    ${params.python_bin} "${binDir()}/prepare_hpv_reference.py" \\
        --gff "${gff}" --type "${type}" --contig "${contig}" \\
        --out-fasta "${contig}.fa" --out-gtf "${contig}.gtf"
    """

    stub:
    """
    printf '>${contig}\\nACGT\\n' > "${contig}.fa"
    printf '${contig}\\tPaVE\\tgene\\t1\\t3\\t.\\t+\\t.\\tgene_id "${type}_E6"; gene_name "E6"; gene_type "protein_coding"; gene_biotype "protein_coding";\\n' > "${contig}.gtf"
    """
}

process MERGE_FASTAS {
    tag "${params.genome_name}"

    input:
    path(human_fasta)
    path(hpv_fastas)

    output:
    path("hybrid_reference.fa")

    script:
    """
    set -euo pipefail
    { cat "${human_fasta}"; awk 1 ${hpv_fastas}; } > hybrid_reference.fa     # awk 1: every HPV file ends with a newline
    """

    stub:
    """
    { cat "${human_fasta}"; awk 1 ${hpv_fastas}; } > hybrid_reference.fa     # awk 1: every HPV file ends with a newline
    """
}

process MERGE_GTFS {
    tag "${params.genome_name}"

    input:
    path(human_gtf)
    path(hpv_gtfs)

    output:
    path("hybrid_reference.gtf")

    script:
    """
    set -euo pipefail
    # The human GTF may be plain or gzipped (10x ships genes.gtf.gz); drop its
    # header comments. mkref does not need sorting, records stay grouped per contig.
    { gzip -cdf "${human_gtf}"; awk 1 ${hpv_gtfs}; } | awk '!/^#/' > hybrid_reference.gtf
    """

    stub:
    """
    { gzip -cdf "${human_gtf}"; awk 1 ${hpv_gtfs}; } | awk '!/^#/' > hybrid_reference.gtf
    """
}

process VALIDATE_FASTA {
    tag "validate-fasta"
    publishDir "${params.outdir}/qc", mode: 'copy', overwrite: true

    input:
    path(fasta)
    val(contigs)

    output:
    path("hybrid_fasta_qc.json")

    script:
    """
    set -euo pipefail
    ${params.python_bin} "${binDir()}/validate_fasta.py" --input "${fasta}" --output hybrid_fasta_qc.json --require-contigs "${contigs}"
    """

    stub:
    """
    echo '{}' > hybrid_fasta_qc.json
    """
}

process VALIDATE_GTF {
    tag "validate-gtf"
    publishDir "${params.outdir}/qc", mode: 'copy', overwrite: true

    input:
    path(gtf)
    val(contigs)

    output:
    path("hybrid_gtf_qc.json")

    script:
    """
    set -euo pipefail
    ${params.python_bin} "${binDir()}/validate_gtf.py" --input "${gtf}" --output hybrid_gtf_qc.json --require-biotype --require-contigs "${contigs}"
    """

    stub:
    """
    echo '{}' > hybrid_gtf_qc.json
    """
}

process CELLRANGER_MKREF {
    tag "${params.genome_name}"
    label 'high_memory'

    input:
    path(fasta)
    path(gtf)

    output:
    path(params.genome_name)

    script:
    def crPath  = params.cellranger_path?.toString()
    def addPath = (crPath && !crPath.startsWith('<')) ? "export PATH=\"${crPath}:\$PATH\"" : ''
    """
    set -euo pipefail
    ${addPath}
    command -v cellranger >/dev/null 2>&1 || { echo "cellranger not found: set --cellranger_path or put it on PATH" >&2; exit 1; }
    cellranger mkref \\
        --genome="${params.genome_name}" \\
        --fasta="${fasta}" \\
        --genes="${gtf}" \\
        --nthreads=${task.cpus} \\
        --memgb=${task.memory.toGiga()}
    [[ -d "${params.genome_name}" ]] || { echo "mkref produced no reference dir" >&2; exit 1; }
    """

    stub:
    """
    mkdir -p "${params.genome_name}/fasta" "${params.genome_name}/genes" "${params.genome_name}/star"
    cp "${fasta}" "${params.genome_name}/fasta/genome.fa"
    gzip -c "${gtf}" > "${params.genome_name}/genes/genes.gtf.gz"
    grep '^>' "${fasta}" | cut -c2- | cut -d' ' -f1 > "${params.genome_name}/star/chrName.txt"
    """
}

process ASSESS_REFERENCE {
    tag "assess"
    publishDir "${params.outdir}/qc", mode: 'copy', overwrite: true

    input:
    path(reference)
    val(contigs)

    output:
    path("hybrid_reference_assessment.md")

    script:
    """
    set -euo pipefail
    ${params.python_bin} "${binDir()}/assess_hybrid_reference.py" \\
        --reference "${reference}" \\
        --hpv-contigs "${contigs}" \\
        --output hybrid_reference_assessment.md
    """

    stub:
    """
    echo "# stub assessment" > hybrid_reference_assessment.md
    """
}

// Last step: identity of every chrHPV* contig by SEQUENCE against NCBI.
// Needs internet unless --verify_offline_cache points at a FASTA of the 8 genomes.
process VERIFY_HPV_STRAINS {
    tag "verify-strains"
    publishDir "${params.outdir}/qc", mode: 'copy', overwrite: true

    input:
    path(reference)
    path(types_tsv)
    val(contigs)
    path(offline_cache)

    output:
    path("hpv_strain_verification.json"), emit: json
    path("hpv_strain_verification.txt"),  emit: table
    path("hpv_canonical_refseqs.fasta"),  emit: canonicals, optional: true

    script:
    def cacheArg = offline_cache.name != 'NO_FILE' ? "--offline-cache \"${offline_cache}\"" : "--cache hpv_canonical_refseqs.fasta"
    """
    set -euo pipefail
    ${params.python_bin} "${binDir()}/verify_hpv_strains.py" \\
        --reference-fasta "${reference}/fasta/genome.fa" \\
        --types-tsv "${types_tsv}" \
        --prefix chrHPV --require-contigs "${contigs}" \\
        ${cacheArg} \\
        --json hpv_strain_verification.json | tee hpv_strain_verification.txt
    """

    stub:
    """
    echo '[]' > hpv_strain_verification.json
    echo 'stub' > hpv_strain_verification.txt
    """
}

// Copies the verified reference into <outdir>. Takes the verification and
// assessment results as inputs only so that it cannot start before both passed.
process PUBLISH_REFERENCE {
    tag "${params.genome_name}"

    input:
    path(reference)
    path(verification)
    path(assessment)

    output:
    path("reference_published.txt")

    script:
    def target = file(params.outdir).toAbsolutePath().toString() + "/" + params.genome_name
    """
    set -euo pipefail
    mkdir -p "\$(dirname '${target}')"
    tmp="${target}.partial.\$\$"
    rm -rf "\$tmp"
    cp -rL "${reference}" "\$tmp"                      # a failing copy leaves the published reference alone
    if [ -e "${target}" ]; then mv "${target}" "${target}.old.\$\$"; fi
    mv "\$tmp" "${target}"
    rm -rf "${target}.old.\$\$"
    echo "${target}" > reference_published.txt
    """
    // No stub block: a stub run copies the (stub) reference like a real one.
}

// Written last: its presence means the reference was built, assessed, verified and published.
process CREATE_MANIFEST {
    tag "manifest"
    publishDir "${params.outdir}", mode: 'copy', overwrite: true

    input:
    path(types_tsv)
    path(verification)
    path(assessment)
    path(refdata_json)
    val(refdata_name)
    path(published)

    output:
    path("build_manifest.json")

    script:
    """
    set -euo pipefail
    ${params.python_bin} - <<'PY'
    import csv, datetime, json, os
    with open("${types_tsv}") as fh:
        types = list(csv.DictReader(fh, delimiter="\\t"))
    refdata_json = "${refdata_json}"
    manifest = {
        "genome_name": "${params.genome_name}",
        "human_base": {
            "refdata_dir": "${refdata_name}",
            "reference_json": json.load(open(refdata_json)) if refdata_json != "NO_FILE" else None,
        },
        "hpv_types": types,
        "strain_verification": json.load(open("${verification}")),
        "assessment": open("${assessment}").read().strip().splitlines()[-1],
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    json.dump(manifest, open("build_manifest.json", "w"), indent=2)
    PY
    """

    stub:
    """
    echo '{}' > build_manifest.json
    """
}
