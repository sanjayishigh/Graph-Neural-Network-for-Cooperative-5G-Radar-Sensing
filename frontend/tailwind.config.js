/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        radar: {
          bg: '#111827',
          sidebar: '#151C29',
          card: '#1F2937',
          secondary: '#273244',
          border: '#374151',
          primaryText: '#F3F4F6',
          secondaryText: '#9CA3AF',
          accent: '#4F7CAC',
          success: '#3F9B7A',
          warning: '#D4A24C',
          error: '#C76B6B',
          fusion: '#8B7BA8',
          teal: '#38A3A5',
        }
      },
      fontFamily: {
        mono: ['JetBrains Mono', 'Menlo', 'Monaco', 'Courier New', 'monospace'],
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
      },
      borderRadius: {
        DEFAULT: '6px',
        sm: '4px',
        md: '6px',
        lg: '8px',
      }
    },
  },
  plugins: [],
}
