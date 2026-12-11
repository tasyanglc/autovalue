export default function EmbedBI({ url }) {
  if (!url) {
    return (
      <p className="text-slate-500">
        Tambahkan URL dashboard eksternal di sini.
      </p>
    );
  }

  return (
    <a
      className="text-blue-600 underline"
      href={url}
      target="_blank"
      rel="noreferrer"
    >
      Buka dashboard eksternal
    </a>
  );
}
