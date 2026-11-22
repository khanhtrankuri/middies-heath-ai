import { Activity, BookOpen, Brain, FileText, ListChecks, ShieldCheck, Thermometer } from "lucide-react";

const STARTERS = [
  { icon: Brain, title: "Đau đầu, chóng mặt", prompt: "Tôi bị đau đầu và hơi chóng mặt" },
  { icon: Thermometer, title: "Ho, sốt, đau họng", prompt: "Tôi ho, đau họng và sốt nhẹ" },
  { icon: Activity, title: "Đau bụng, tiêu hóa", prompt: "Tôi đau bụng sau khi ăn" },
] as const;

const STEPS = [
  { icon: ListChecks, title: "Hỏi từng bước", text: "Vài câu ngắn về thời gian, mức độ và dấu hiệu đi kèm." },
  { icon: BookOpen, title: "Có nguồn tham khảo", text: "Gợi ý kèm trích dẫn từ tài liệu y khoa đã chọn lọc." },
  { icon: FileText, title: "Tóm tắt cho bác sĩ", text: "Bản tóm tắt in được để mang theo khi đi khám." },
] as const;

/** Empty state for a fresh conversation: what MedAI does, how, and one-tap starters. */
export function Welcome({ disabled, onStart }: { disabled: boolean; onStart: (prompt: string) => void }) {
  return (
    <section className="welcome" aria-labelledby="welcome-title">
      <div className="welcome-hero">
        <span className="welcome-mark" aria-hidden="true"><ShieldCheck size={22} /></span>
        <h2 id="welcome-title" className="welcome-title">Hôm nay bạn đang gặp triệu chứng gì?</h2>
        <p className="welcome-lead">MedAI giúp bạn sắp xếp triệu chứng, nhận biết dấu hiệu cần đi khám và chuẩn bị thông tin cho bác sĩ.</p>
      </div>

      <div className="starters" role="group" aria-label="Bắt đầu nhanh">
        {STARTERS.map(({ icon: Icon, title, prompt }) => (
          <button key={prompt} type="button" className="starter" disabled={disabled} onClick={() => onStart(prompt)}>
            <span className="starter-icon" aria-hidden="true"><Icon size={18} /></span>
            <span className="starter-text"><strong>{title}</strong><span>“{prompt}”</span></span>
          </button>
        ))}
      </div>

      <ol className="how" aria-label="Cách MedAI hoạt động">
        {STEPS.map(({ icon: Icon, title, text }) => (
          <li key={title} className="how-item">
            <Icon size={16} aria-hidden="true" />
            <div><strong>{title}</strong><p>{text}</p></div>
          </li>
        ))}
      </ol>
    </section>
  );
}
