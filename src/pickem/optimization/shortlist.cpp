#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <queue>
#include <vector>

using Word = uint64_t;
constexpr int draws = 16384, words = draws/64;
using Masks = std::array<std::array<Word, words>, 5>;
using Ticket = std::array<int,4>; // passes, 3-0, advances, 0-3
int main() {
    std::ifstream file("search.bin", std::ios::binary);
    std::array<std::array<std::array<Word, words>, 16>, 4> hits{};
    std::array<unsigned char,16> row;
    for (int i=0;i<draws;i++) {
        if (!file.read(reinterpret_cast<char*>(row.data()),16)) return 2;
        for (int t=0;t<16;t++) hits.at(row[t])[t][i/64] |= Word(1)<<(i%64);
    }
    if (file.peek()!=EOF) return 3;
    std::vector<Masks> mid;
    mid.reserve(8008);
    std::array<int,65536> lookup{};
    for (unsigned mask=0;mask<65536;mask++) {
        if (std::popcount(mask)!=6) continue;
        lookup[mask]=mid.size();
        auto &levels=mid.emplace_back();
        for (unsigned t=0;t<16;t++) if ((mask>>t)&1)
            for(int w=0;w<words;w++) {
                Word h=hits[2][t][w];
                for(int k=4;k>=1;k--) levels[k][w]|=h&levels[k-1][w];
                levels[0][w]|=h;
            }
    }
    std::priority_queue<Ticket,std::vector<Ticket>,std::greater<Ticket>> best;
    int checked=0;
    for (int a=0;a<16;a++) for(int b=a+1;b<16;b++)
    for (int c=0;c<16;c++) for(int d=c+1;d<16;d++) {
        unsigned high=(1<<a)|(1<<b),low=(1<<c)|(1<<d);
        if (high&low) continue;
        Masks exact;
        for(int w=0;w<words;w++) {
            Word A=hits[1][a][w],B=hits[1][b][w],C=hits[3][c][w],D=hits[3][d][w];
            Word p=~(A|B),q=A^B,r=A&B,x=~(C|D),y=C^D,z=C&D;
            exact[0][w]=p&x; exact[1][w]=(p&y)|(q&x);
            exact[2][w]=(p&z)|(q&y)|(r&x); exact[3][w]=(q&z)|(r&y); exact[4][w]=r&z;
        }
        unsigned left=65535^(high|low);
        for(unsigned m=left;m;m=(m-1)&left) {
            if(std::popcount(m)!=6) continue;
            const auto &levels=mid[lookup[m]];
            int passed=0;
            for(int w=0;w<words;w++) {
                Word ok=0;
                for(int k=0;k<5;k++) ok|=exact[k][w]&levels[4-k][w];
                passed+=std::popcount(ok);
            }
            checked++;
            Ticket ticket={passed,int(high),int(m),int(low)};
            if(best.size()<2048) best.push(ticket);
            else if(ticket>best.top()) {best.pop();best.push(ticket);}
        }
    }
    if(checked!=10090080) return 4;
    std::ofstream result("shortlist.txt");
    while(!best.empty()) {
        auto t=best.top();best.pop();
        result<<t[0]<<" "<<t[1]<<" "<<t[2]<<" "<<t[3]<<"\n";
    }
    std::cout<<checked<<" legal tickets checked\n";
}
