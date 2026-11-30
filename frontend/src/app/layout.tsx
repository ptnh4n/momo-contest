import type { Metadata } from "next";
import { JetBrains_Mono, Plus_Jakarta_Sans } from "next/font/google";
import { Toaster } from "sonner";
import "./globals.css";

const plusJakartaSans = Plus_Jakarta_Sans({
  variable: "--font-sans",
  subsets: ["latin", "vietnamese"],
  weight: ["400", "500", "600", "700", "800"],
});

const jetBrainsMono = JetBrains_Mono({
  variable: "--font-mono",
  subsets: ["latin", "vietnamese"],
  weight: ["400", "500", "600", "700"],
});

export const metadata: Metadata = {
  title: "SafePay Agent",
  description:
    "Trợ lý AI hỗ trợ thanh toán ví điện tử MoMo — Lá chắn bảo mật 3D & Privacy-by-Design",
};

const STRIP_EXTENSION_ATTRS_SCRIPT = `(function(){try{var c=function(r){if(!r||!r.querySelectorAll)return;var l=r.querySelectorAll("[bis_skin_checked]");for(var i=0;i<l.length;i++)l[i].removeAttribute("bis_skin_checked")};c(document.documentElement);var o=new MutationObserver(function(m){for(var i=0;i<m.length;i++){var x=m[i];if(x.type==="attributes"&&x.attributeName==="bis_skin_checked"&&x.target){x.target.removeAttribute("bis_skin_checked")}else if(x.type==="childList"){for(var j=0;j<x.addedNodes.length;j++){var n=x.addedNodes[j];if(n&&n.nodeType===1){if(n.hasAttribute&&n.hasAttribute("bis_skin_checked"))n.removeAttribute("bis_skin_checked");c(n)}}}}});o.observe(document.documentElement,{attributes:true,attributeFilter:["bis_skin_checked"],childList:true,subtree:true});window.addEventListener("load",function(){setTimeout(function(){o.disconnect()},2000)},{once:true});setTimeout(function(){o.disconnect()},6000)}catch(e){}})();`;

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="vi"
      suppressHydrationWarning
      className={`${plusJakartaSans.variable} ${jetBrainsMono.variable} dark h-full antialiased`}
    >
      <head suppressHydrationWarning>
        <script
          id="strip-ext-attrs"
          suppressHydrationWarning
          dangerouslySetInnerHTML={{ __html: STRIP_EXTENSION_ATTRS_SCRIPT }}
        />
      </head>
      <body
        suppressHydrationWarning
        className="h-[100dvh] overflow-hidden bg-[#0A0612] text-slate-100 font-sans antialiased selection:bg-[#D82D8B]/35 selection:text-pink-100"
      >
        {children}
        <Toaster position="top-center" theme="dark" richColors />
      </body>
    </html>
  );
}
