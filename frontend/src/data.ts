export const exercises = [
  { key: 'abs_side_bend', name: 'Abs Side Bend', category: 'Core', muscles: 'Obliques, abdominal muscles', description: 'Train your obliques with a controlled side bend.', steps: ['Stand tall with feet about shoulder-width apart.', 'Brace your core and bend gently to one side.', 'Return to center under control without twisting.'], criteria: ['Side bend range', 'Torso alignment', 'Return control'], mistake: 'Torso rotation', correction: 'Keep your shoulders facing forward and move only through a comfortable side bend.', video: 'dumbbell side bend proper form' },
  { key: 'biceps_curl', name: 'Biceps Curl', category: 'Upper body', muscles: 'Biceps, brachialis', description: 'Isolate your biceps with a smooth, strict curl.', steps: ['Stand upright with elbows close to your sides.', 'Curl the weight toward your shoulders without swinging.', 'Lower until your arms are comfortably extended.'], criteria: ['Elbow stability', 'Curl range', 'Lowering control'], mistake: 'Elbow drift', correction: 'Keep your upper arms close to your ribs throughout the curl.', video: 'dumbbell bicep curl proper form tutorial' },
  { key: 'lateral_raise', name: 'Dumbbell Lateral Raise', category: 'Upper body', muscles: 'Deltoids, upper traps', description: 'Raise dumbbells to the sides with steady shoulders and control.', steps: ['Stand tall with a slight bend in the elbows.', 'Raise your arms out to the sides to a comfortable height.', 'Lower slowly without shrugging.'], criteria: ['Raise height', 'Shoulder elevation', 'Arm symmetry'], mistake: 'Shoulder shrug', correction: 'Relax your traps and lead the movement with your elbows.', video: 'dumbbell lateral raise proper form' },
  { key: 'shoulder_press', name: 'Dumbbell Shoulder Press', category: 'Upper body', muscles: 'Deltoids, triceps', description: 'Press dumbbells overhead while keeping your trunk steady.', steps: ['Start with the dumbbells near shoulder height.', 'Brace your trunk and press upward smoothly.', 'Lower the weights with control to the starting position.'], criteria: ['Press range', 'Arm symmetry', 'Trunk stability'], mistake: 'Back arch', correction: 'Brace your abdomen and use a comfortable range without leaning back.', video: 'dumbbell shoulder press proper form' },
  { key: 'bent_over_row', name: 'Bent-Over Dumbbell Row', category: 'Upper body', muscles: 'Lats, rhomboids, rear deltoids', description: 'Train your upper back with a controlled bent-over row.', steps: ['Hinge at the hips with a neutral spine.', 'Pull the dumbbells toward your hips with elbows close.', 'Lower in control without rotating your torso.'], criteria: ['Torso stability', 'Elbow path', 'Shoulder control'], mistake: 'Torso rotation', correction: 'Keep your shoulders square and use a lighter load if needed.', video: 'bent over dumbbell row proper form' },
  { key: 'tricep', name: 'Tricep', category: 'Upper body', muscles: 'Triceps', description: 'Practice controlled elbow extension for your triceps.', steps: ['Set your upper arm in the position shown in the exercise guide.', 'Extend your elbow through a comfortable range.', 'Return slowly without swinging your upper arm.'], criteria: ['Elbow alignment', 'Extension range', 'Upper-arm stability'], mistake: 'Elbow movement', correction: 'Keep your upper arm steady and reduce the load if needed.', video: 'triceps extension proper form' },
  { key: 'push_up', name: 'Push-up', category: 'Upper body', muscles: 'Chest, triceps, anterior deltoids', description: 'Build pressing strength while maintaining a steady plank.', steps: ['Start in a high plank with hands just outside shoulder width.', 'Lower your chest with elbows angled back.', 'Press up while keeping hips and shoulders moving together.'], criteria: ['Body alignment', 'Elbow angle', 'Pressing depth'], mistake: 'Hip sag', correction: 'Brace your core and glutes before lowering.', video: 'push up proper form tutorial' },
] as const;

export type Exercise = (typeof exercises)[number];
export type Session = {
  id: string;
  exercise: Exercise;
  date: Date;
  scores: number[];
  totalReps?: number;
  overallScore?: number | null;
  mistakes?: Array<{ code: string; message: string; occurrences: number }>;
  repDetails?: Array<{ rep: number; score?: number | null; comments: string[]; rule_scores: Record<string, number | null>; details: Record<string, unknown> }>;
  exerciseDetails?: Record<string, unknown>;
  report?: import('./api/client.ts').WorkoutReportResponse;
};
export function daysAgo(offset: number) {
  const date = new Date();
  date.setHours(12, 0, 0, 0);
  date.setDate(date.getDate() - offset);
  return date;
}
export const mean = (values: number[]) => values.length ? Math.round(values.reduce((a, b) => a + b, 0) / values.length) : 0;
export function formatScore(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '—';
  return Number(value.toFixed(1)).toString();
}
export function createSample(exercise: Exercise, date: Date, index: number, reps = 12, score = 87): Session {
  const variation = [4, -2, 2, -6, 6, 0, -4, 2, -2, 3, -3, 0];
  const scores = Array.from({ length: reps }, (_, i) => Math.max(0, Math.min(100, score + variation[i % variation.length])));
  return { id: `sample-${index}`, exercise, date, scores, totalReps: reps, overallScore: mean(scores) };
}
const layout = [
  [5, 0, 12, 92], [6, 0, 12, 89], [0, 0, 12, 88], [2, 1, 15, 86], [3, 3, 12, 83], [1, 5, 14, 88],
  [4, 5, 12, 87], [5, 8, 12, 85], [0, 9, 16, 84], [1, 12, 10, 82],
  [6, 12, 12, 84], [3, 15, 14, 83], [5, 16, 12, 79], [1, 18, 12, 80],
  [2, 20, 15, 81], [4, 23, 11, 78], [0, 25, 15, 77], [6, 27, 12, 76],
];
export const samples = layout.map(([exercise, day, reps, score], i) => createSample(exercises[exercise], daysAgo(day), i, reps, score));
export const dateLabel = (date: Date) => date.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
export const questions = ['How am I progressing?', 'What is my most common mistake?', 'How can I improve my form?', 'What should I focus on next?'];
export const mistakes = (sessions: Session[]) => exercises.map(exercise => ({
  exercise,
  count: sessions.filter(session => session.exercise.key === exercise.key).reduce((acc, session) =>
    acc + (session.mistakes?.length
      ? session.mistakes.reduce((sum, mistake) => sum + mistake.occurrences, 0)
      : session.scores.filter(score => score < 85).length), 0),
})).filter(item => item.count).sort((a, b) => b.count - a.count);
export function coachReply(question: string, sessions: Session[]) {
  const lower = question.toLowerCase();
  const exercise = exercises.find(item => lower.includes(item.name.toLowerCase()));
  const focus = exercise ? sessions.filter(session => session.exercise === exercise) : sessions;
  if (lower.includes('mistake')) {
    const top = mistakes(focus)[0];
    return top ? `${top.exercise.mistake} appears most often in the sample reports (${top.count} flagged reps). ${top.exercise.correction}` : 'There are no flagged reps in those sample sessions.';
  }
  if (exercise) {
    const recent = focus.slice(0, 3);
    if (!recent.length) return `There are no sample sessions for ${exercise.name} yet.`;
    return `Your latest ${exercise.name} sample scores, newest first: ${recent.map(session => `${mean(session.scores)}/100 on ${dateLabel(session.date)}`).join(', ')}. ${exercise.correction}`;
  }
  if (lower.includes('decreasing')) {
    const latest = mean(sessions.slice(0, 4).map(session => mean(session.scores)));
    const earlier = mean(sessions.slice(4, 8).map(session => mean(session.scores)));
    return `The last four sample sessions average ${latest}/100, compared with ${earlier}/100 in the preceding four. For a more useful comparison, look at sessions for the same exercise in My Progress.`;
  }
  const ranked = exercises.map(item => ({ item, scores: sessions.filter(session => session.exercise === item).map(session => mean(session.scores)) })).filter(entry => entry.scores.length).sort((a, b) => mean(a.scores) - mean(b.scores));
  const weakest = ranked[0];
  return weakest ? `Based on the sample sessions, ${weakest.item.name} is a good exercise to revisit. It has the lowest average score (${mean(weakest.scores)}/100). ${weakest.item.correction}` : 'Try one of the suggested questions to explore the sample workout data.';
}
