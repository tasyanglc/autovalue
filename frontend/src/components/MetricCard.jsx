export default function MetricCard({ label, value }) {
  return (
    <article className="rounded-xl border border-slate-200 bg-white p-6">
      <p className="mb-3 text-slate-500">{label}</p>
      <strong className="text-3xl">{value}</strong>
    </article>
  );
}
