import { ChatContainer } from "@/components/ChatContainer";

export default function HomePage() {
  return (
    <div
      suppressHydrationWarning
      className="flex h-[100dvh] w-full items-center justify-center md:p-4 lg:p-6"
    >
      <ChatContainer />
    </div>
  );
}
