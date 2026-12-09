export const exercises = [
  { name: 'Abs', category: 'Core', muscles: 'Abdominals, obliques', description: 'Build core control with a deliberate, comfortable crunch.', steps: ['Lie on your back with knees bent and feet flat.', 'Exhale and gently lift your shoulder blades without pulling on your neck.', 'Lower slowly and reset before the next repetition.'], criteria: ['Torso flexion', 'Neck alignment', 'Lowering control'], mistake: 'Neck pulling', correction: 'Keep your chin gently tucked and let your ribs guide the lift.', video: 'how to do an abdominal crunch proper form' },
  { name: 'Back', category: 'Upper body', muscles: 'Lats, rhomboids, rear deltoids', description: 'Train your upper back with a controlled dumbbell row.', steps: ['Hinge at the hips with a neutral spine.', 'Pull the dumbbell toward your hip, keeping your elbow close.', 'Lower in control without rotating your torso.'], criteria: ['Torso stability', 'Elbow path', 'Scapular control'], mistake: 'Torso rotation', correction: 'Keep your shoulders square and use a lighter load if needed.', video: 'how to dumbbell row proper form' },
  { name: 'Bicep Curl', category: 'Upper body', muscles: 'Biceps, brachialis', description: 'Isolate your biceps with a smooth, strict curl.', steps: ['Stand upright with elbows close to your sides.', 'Curl the weight toward your shoulders without swinging.', 'Lower until your arms are comfortably extended.'], criteria: ['Elbow stability', 'Curl range', 'Eccentric tempo'], mistake: 'Elbow drift', correction: 'Keep your upper arms close to your ribs throughout the curl.', video: 'dumbbell bicep curl proper form tutorial' },
  { name: 'Push-up', category: 'Upper body', muscles: 'Chest, triceps, anterior deltoids', description: 'Build pressing strength while maintaining a steady plank.', steps: ['Start in a high plank with hands just outside shoulder width.', 'Lower your chest with elbows angled back.', 'Press up while keeping hips and shoulders moving together.'], criteria: ['Body alignment', 'Elbow angle', 'Pressing depth'], mistake: 'Hip sag', correction: 'Brace your core and glutes before lowering.', video: 'push up proper form tutorial' },
  { name: 'Shoulder', category: 'Upper body', muscles: 'Deltoids, upper traps', description: 'Develop shoulder control with a dumbbell lateral raise.', steps: ['Stand tall with a slight bend in the elbows.', 'Raise your arms out to the sides to a comfortable height.', 'Lower slowly without shrugging.'], criteria: ['Raise height', 'Shoulder elevation', 'Arm symmetry'], mistake: 'Shoulder shrug', correction: 'Relax your traps and lead the movement with your elbows.', video: 'dumbbell lateral raise proper form' },
  { name: 'Squat', category: 'Lower body', muscles: 'Quads, glutes, hamstrings', description: 'Practice a strong squat with steady feet and controlled depth.', steps: ['Stand with feet around shoulder width and toes slightly out.', 'Sit down between your hips, allowing knees to follow your toes.', 'Drive through your feet to stand tall again.'], criteria: ['Squat depth', 'Knee tracking', 'Torso control'], mistake: 'Knee cave', correction: 'Keep your knees tracking in the same direction as your toes.', video: 'bodyweight squat proper form tutorial' },
  { name: 'Tricep', category: 'Upper body', muscles: 'Triceps', description: 'Train elbow extension with an overhead dumbbell extension.', steps: ['Hold a light dumbbell overhead with both hands.', 'Bend your elbows to lower the weight behind your head.', 'Extend your elbows without flaring them outward.'], criteria: ['Elbow alignment', 'Extension range', 'Upper-arm stability'], mistake: 'Elbow flare', correction: 'Keep your elbows pointing forward and reduce the load if needed.', video: 'overhead triceps extension proper form' },
] as const;

export type Exercise = (typeof exercises)[number];
export type Session = { id: string; exercise: Exercise; date: Date; scores: number[] };
export function daysAgo(offset: number) {
  const date = new Date();
  date.setHours(12, 0, 0, 0);
  date.setDate(date.getDate() - offset);
  return date;
}
export const mean = (values: number[]) => values.length ? Math.round(values.reduce((a, b) => a + b, 0) / values.length) : 0;
export function createSample(exercise: Exercise, date: Date, index: number, reps = 12, score = 87): Session {
  const variation = [4, -2, 2, -6, 6, 0, -4, 2, -2, 3, -3, 0];
  return { id: `sample-${index}`, exercise, date, scores: Array.from({ length: reps }, (_, i) => Math.max(0, Math.min(100, score + variation[i % variation.length]))) };
}
const layout = [
  [5, 0, 12, 92], [6, 0, 12, 89], [0, 0, 12, 88], [2, 1, 15, 86], [3, 3, 12, 83], [1, 5, 14, 88],
  [4, 5, 12, 87], [5, 8, 12, 85], [0, 9, 16, 84], [1, 12, 10, 82],
  [6, 12, 12, 84], [3, 15, 14, 83], [5, 16, 12, 79], [1, 18, 12, 80],
  [2, 20, 15, 81], [4, 23, 11, 78], [0, 25, 15, 77], [6, 27, 12, 76],
];
export const samples = layout.map(([exercise, day, reps, score], i) => createSample(exercises[exercise], daysAgo(day), i, reps, score));
export const dateLabel = (date: Date) => date.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
export const questions = ['Am I improving in Squat?', 'What is my most common mistake?', 'Compare my last three Back sessions.', 'Why is my exercise score decreasing?', 'Which exercise should I improve?'];
export const mistakes = (sessions: Session[]) => exercises.map(exercise => ({
  exercise, count: sessions.filter(session => session.exercise === exercise).reduce((acc, session) => acc + session.scores.filter(score => score < 85).length, 0),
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
