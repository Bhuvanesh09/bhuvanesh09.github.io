// The limits on what one page makes a reader download.
const limits = { page: 500_000, withMedia: 3_000_000 };

/** A video or the chart library. A page can't explain some things without one, so these count towards the larger limit only. */
const isMedia = (name: string): boolean => /\.mp4$|\/plotly[^/]*\.js$/.test(name);

/** `sizes` holds every file the page loads, by address, in bytes as they travel. Says what is too heavy and what to do. */
export function tooHeavy(sizes: Map<string, number>): string[] {
  const files = [...sizes].toSorted(([, a], [, b]) => b - a);
  const check = (kind: string, counted: typeof files, limit: number): string[] => {
    const total = counted.reduce((sum, [, size]) => sum + size, 0);
    if (total <= limit) return [];
    const largest = counted.slice(0, 5).map(([name, size]) => `${kilobytes(size)} ${name}`);
    return [
      `${kind} is ${kilobytes(total)}, the limit is ${kilobytes(limit)}. The largest files are ${largest.join(", ")}. ` +
        "Use the image or video shortcode with a smaller or shorter file, or trim a font with fonts/trim_junicode.py. " +
        "Raise the limit in checks/weight.ts only if the page is worth the wait on a phone",
    ];
  };
  return [
    ...check(
      "The page without video and charts",
      files.filter(([name]) => !isMedia(name)),
      limits.page,
    ),
    ...check("The whole page", files, limits.withMedia),
  ];
}

const kilobytes = (bytes: number): string => `${Math.round(bytes / 1000)} KB`;
