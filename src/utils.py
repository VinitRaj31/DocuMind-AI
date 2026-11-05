"""
DocuMind AI: Utility Functions
Includes automated enterprise PDF generation (via ReportLab) and metric formatters.
"""

from pathlib import Path
from typing import Dict, Any


def generate_sample_enterprise_pdf(output_path: str | Path) -> Path:
    """
    Generates a realistic multi-page enterprise policy PDF for instant testing and demonstration.
    """
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out_file),
        pagesize=letter,
        rightMargin=54,
        leftMargin=54,
        topMargin=54,
        bottomMargin=54,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=12,
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#64748B"),
        spaceAfter=18,
    )
    h1_style = ParagraphStyle(
        "Heading1_Custom",
        parent=styles["Heading2"],
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=14,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body_Custom",
        parent=styles["BodyText"],
        fontSize=10,
        leading=15,
        textColor=colors.HexColor("#334155"),
        spaceAfter=8,
    )
    bullet_style = ParagraphStyle(
        "Bullet_Custom",
        parent=body_style,
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=4,
    )

    story = []

    # Title & Metadata (Page 1)
    story.append(Paragraph("DocuMind Global Corp - Enterprise Information Security & Data Governance Policy", title_style))
    story.append(Paragraph("Document Ref: POL-SEC-2026-V4 | Classification: INTERNAL CONFIDENTIAL | Effective Date: January 1, 2026", subtitle_style))
    story.append(Spacer(1, 12))

    story.append(Paragraph("1. Purpose and Scope", h1_style))
    story.append(Paragraph(
        "This policy defines mandatory security standards, identity verification protocols, and access management requirements across all "
        "DocuMind Global operating environments. All full-time employees, contractors, and third-party vendors with system credentials "
        "must adhere strictly to these guidelines. Violations are subject to disciplinary review, up to and including termination of employment.",
        body_style
    ))

    story.append(Paragraph("2. Identity & Access Management (IAM)", h1_style))
    story.append(Paragraph(
        "Access to enterprise workloads adheres strictly to the Principle of Least Privilege (PoLP) and Role-Based Access Control (RBAC).",
        body_style
    ))
    story.append(Paragraph("• <b>Multi-Factor Authentication (MFA):</b> FIDO2-compliant hardware security keys or authenticator push tokens are mandatory for all logins. SMS-based OTP verification is strictly prohibited.", bullet_style))
    story.append(Paragraph("• <b>Password Complexity:</b> Minimum 16 characters comprising uppercase, lowercase, numbers, and symbols. Passwords do not expire unless suspicious activity is flagged.", bullet_style))
    story.append(Paragraph("• <b>Entitlement Reviews:</b> Privileged user access must be audited and re-certified on a quarterly basis (every 90 days) by department heads.", bullet_style))
    story.append(Paragraph("• <b>Offboarding SLA:</b> User accounts for terminated personnel must be revoked within 60 minutes of formal notification by Human Resources.", bullet_style))

    story.append(Spacer(1, 14))
    story.append(Paragraph("3. Data Classification and Encryption Standards", h1_style))
    story.append(Paragraph(
        "Data assets are categorized into four tiers: Public, Internal, Confidential, and Restricted. "
        "Customer personally identifiable information (PII) and financial transaction ledgers are automatically classified as Restricted.",
        body_style
    ))
    story.append(Paragraph("• <b>Encryption at Rest:</b> All databases, object storage buckets (S3/GCS), and persistent block volumes must employ AES-256 encryption managed via Customer-Managed Encryption Keys (CMEK).", bullet_style))
    story.append(Paragraph("• <b>Encryption in Transit:</b> Transport Layer Security (TLS) version 1.3 is strictly enforced for all public API endpoints and microservice-to-microservice RPC traffic.", bullet_style))

    # Page 2
    story.append(PageBreak())

    story.append(Paragraph("4. Incident Response and Breach Notification SLAs", h1_style))
    story.append(Paragraph(
        "The Security Operations Center (SOC) operates 24/7/365 to triage, contain, and remediate cybersecurity events.",
        body_style
    ))
    story.append(Paragraph("• <b>P1 (Critical Threat):</b> Active data exfiltration or ransomware execution. Target containment within 15 minutes; executive leadership notification within 30 minutes.", bullet_style))
    story.append(Paragraph("• <b>P2 (High Threat):</b> Unauthorized lateral movement or compromised credential alert. Target containment within 2 hours.", bullet_style))
    story.append(Paragraph("• <b>Regulatory Notification:</b> In the event of a verified breach involving EU citizen PII, the Data Protection Officer (DPO) must notify supervisory authorities within 72 hours per GDPR Article 33.", bullet_style))
    story.append(Paragraph("• <b>Forensic Audit Logs:</b> All identity and network audit logs must be immutably stored in cold storage for a minimum retention period of 365 days.", bullet_style))

    story.append(Spacer(1, 14))
    story.append(Paragraph("5. Enterprise Generative AI and LLM Usage Guardrails", h1_style))
    story.append(Paragraph(
        "To foster innovation while mitigating intellectual property leakages, employee usage of Generative AI tools is governed by the following rules:",
        body_style
    ))
    story.append(Paragraph("• <b>Prohibited Inputs:</b> Employees are strictly prohibited from submitting proprietary source code, customer personal data, non-public financial results, or customer legal contracts to public consumer LLMs.", bullet_style))
    story.append(Paragraph("• <b>Approved AI Gateways:</b> Internal Retrieval-Augmented Generation (RAG) assistants (such as DocuMind AI) operating on isolated enterprise infrastructure with strict data isolation are fully approved for internal knowledge lookup.", bullet_style))
    story.append(Paragraph("• <b>Human-in-the-Loop Review:</b> Any AI-generated code or executive document must undergo peer review prior to production deployment or distribution to external partners.", bullet_style))

    story.append(Spacer(1, 14))
    story.append(Paragraph("6. Remote Work & Endpoint Security", h1_style))
    story.append(Paragraph("• Corporate laptops must have whole-disk encryption (BitLocker / FileVault) enabled.", bullet_style))
    story.append(Paragraph("• Split-tunnel VPNs are restricted; all remote traffic to internal VPCs must traverse the Zero-Trust Network Access (ZTNA) gateway.", bullet_style))
    story.append(Paragraph("• Lost or stolen equipment must be reported immediately to security-ops@documind.internal.", bullet_style))

    doc.build(story)
    return out_file


if __name__ == "__main__":
    test_pdf = Path(__file__).resolve().parent.parent / "sample_docs" / "enterprise_security_policy.pdf"
    generate_sample_enterprise_pdf(test_pdf)
    print(f"Sample PDF successfully generated at: {test_pdf}")
