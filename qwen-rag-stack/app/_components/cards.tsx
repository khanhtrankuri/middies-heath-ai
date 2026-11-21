import { AlertTriangle, BookOpen, ExternalLink, Phone, ShieldAlert } from "lucide-react";
import { useId } from "react";
import { CARE_LEVEL_LABEL, type ConsultationResponse, safeSourceUrl } from "../consultation";

const CARE_TONE = { routine: "info", soon: "warning", urgent: "danger" } as const;

export function Tag({ tone = "neutral", children }: { tone?: "danger" | "warning" | "success" | "info" | "neutral"; children: React.ReactNode }) {
  return <span className="tag" data-tone={tone}>{children}</span>;
}

export function AssessmentCard({ result }: { result: ConsultationResponse }) {
  const titleId = useId();
  const assessment = result.assessment;
  if (result.action !== "FINALIZE" || !assessment?.eligible) return null;
  const candidates = assessment.candidate_conditions;
  return (
    <section className="card" aria-labelledby={titleId}>
      <header className="card-head">
        <span className="eyebrow">Khả năng liên quan</span>
        <Tag tone="warning">Không phải chẩn đoán</Tag>
      </header>
      <h3 id={titleId} className="card-title">
        {candidates.length ? "Các tình trạng có thể cần cân nhắc" : "Chưa thể gợi ý tình trạng cụ thể"}
      </h3>
      {candidates.length > 0 && assessment.knowledge_provenance?.clinical_review !== "reviewed" && (
        <p className="note">Danh sách dựa trên luật tham khảo do nhóm phát triển soạn, chưa được bác sĩ thẩm định.</p>
      )}
      {candidates.length ? (
        <ol className="conditions">
          {candidates.map((item) => (
            <li key={item.name} className="condition">
              <div className="condition-main">
                <strong>{item.name}</strong>
                <p>{item.explanation}</p>
                {item.supporting_evidence.length > 0 && <p className="evidence"><b>Dựa trên:</b> {item.supporting_evidence.join("; ")}</p>}
                {item.missing_evidence.length > 0 && <p className="evidence"><b>Chưa xác nhận:</b> {item.missing_evidence.join("; ")}</p>}
              </div>
              <Tag tone={CARE_TONE[item.care_level]}>{CARE_LEVEL_LABEL[item.care_level]}</Tag>
            </li>
          ))}
        </ol>
      ) : (
        <p className="callout" data-tone="warning">{assessment.uncertainty || "Chưa đủ căn cứ để gợi ý một tình trạng cụ thể; hệ thống không đoán bệnh khi thiếu thông tin."}</p>
      )}
      {candidates.length > 0 && assessment.uncertainty && <p className="note">{assessment.uncertainty}</p>}
      <div className="next-step"><strong>Bước tiếp theo</strong><p>{assessment.next_action}</p></div>
      {assessment.missing_information.length > 0 && <p className="note">Thông tin còn thiếu: {assessment.missing_information.join(", ")}.</p>}
      <p className="disclaimer">{assessment.disclaimer}</p>
    </section>
  );
}

export function Sources({ result }: { result: ConsultationResponse }) {
  if (result.action === "ASK_MORE" || result.action === "EMERGENCY" || result.action === "OUT_OF_SCOPE") return null;
  const grounded = result.grounding_status === "grounded" && result.citations.length > 0;
  return (
    <details className="card sources" open={!grounded}>
      <summary className="card-head">
        <span className="eyebrow"><BookOpen size={14} aria-hidden="true" /> Nguồn tham khảo ({result.citations.length})</span>
        <Tag tone={grounded ? "success" : "warning"}>{grounded ? "Có trích dẫn" : "Chưa kiểm chứng"}</Tag>
      </summary>
      {result.citations.length ? (
        <ul className="source-list">
          {result.citations.map((source) => {
            const url = safeSourceUrl(source.source_url);
            return (
              <li key={source.citation_id} className="source">
                <div className="source-title"><span className="cite">[{source.citation_id}]</span><strong>{source.title ?? "Tài liệu tham khảo"}</strong></div>
                {(source.organization || source.publication_date) && <p className="meta">{[source.organization, source.publication_date].filter(Boolean).join(" · ")}</p>}
                <p className="meta">
                  {source.review_status === "clinician_reviewed" ? "Đã có rà soát chuyên môn" : source.review_status === "source_checked" ? "Đã kiểm tra xuất xứ nguồn" : "Chưa thẩm định"}
                  {source.source_version ? ` · ${source.source_version}` : ""}
                  {[source.section && ` · Mục ${source.section}`, source.page && ` · Trang ${source.page}`].filter(Boolean).join("")}
                </p>
                <p className="snippet">{source.snippet}</p>
                {url && <a className="link" href={url} target="_blank" rel="noopener noreferrer">Mở nguồn <ExternalLink size={13} aria-hidden="true" /><span className="sr-only"> (mở tab mới)</span></a>}
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="callout" data-tone="warning">Câu trả lời chưa có nguồn tham khảo được xác nhận. Hãy trao đổi với nhân viên y tế để được đánh giá phù hợp.</p>
      )}
      {result.disclaimer && <p className="disclaimer">{result.disclaimer}</p>}
    </details>
  );
}

export function EmergencyCard({ flags, selfHarm }: { flags?: string[]; selfHarm?: boolean }) {
  return (
    <section className="emergency" role="alert">
      <div className="emergency-head"><ShieldAlert size={20} aria-hidden="true" /><strong>Cần trợ giúp khẩn cấp</strong></div>
      <p>{selfHarm
        ? "Bạn không phải đối mặt một mình. Hãy gọi 115 hoặc đến cơ sở cấp cứu gần nhất, và nhờ một người bạn tin tưởng ở cạnh bạn."
        : "Gọi 115 (Việt Nam) hoặc đến khoa Cấp cứu gần nhất. Nếu có thể, hãy nhờ người thân đi cùng; không nên chờ tư vấn trực tuyến."}</p>
      {flags && flags.length > 0 && <p className="emergency-flags"><AlertTriangle size={14} aria-hidden="true" /> Dấu hiệu được ghi nhận: {flags.join(", ")}.</p>}
      <a className="btn btn-danger btn-lg" href="tel:115"><Phone size={18} aria-hidden="true" /> Gọi 115 ngay</a>
    </section>
  );
}
