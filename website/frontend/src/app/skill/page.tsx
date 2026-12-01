import type { Metadata } from "next";
import { SkillOverview } from "@/components/SkillOverview";

export const metadata: Metadata = { title: "Skill Design — OptiSkill" };

export default function SkillPage() {
  return (
    <div className="mx-auto max-w-3xl px-4 py-12 sm:px-6">
      <h1 className="text-3xl font-bold tracking-tight">Skill Design</h1>
      <p className="mt-3 text-neutral-600 dark:text-neutral-400">OptiSkill 端載入的 OR Skill 的結構與設計重點。</p>
      <SkillOverview />
    </div>
  );
}
