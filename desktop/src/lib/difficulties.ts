/** The difficulties to chart: the saved selection, in the order the engine
 *  lists them. A selection that is empty, or that names nothing this version
 *  offers, reads as the defaults. */
export function chosenDifficulties(saved: unknown, offered: string[], defaults: string[]): string[] {
  const picked = Array.isArray(saved) ? offered.filter((d) => saved.includes(d)) : [];
  return picked.length ? picked : [...defaults];
}
